"""Run the AgentAudit evaluation on vast.ai: one instance per dataset, results back to this Mac.

    python3 cloud/launch.py offers  [--gpus N] [--gpu-name H100_SXM]       # what is for rent, no renting
    python3 cloud/launch.py pilot   [--dataset r-judge] [--gpus 1] [--yes] # 1 GPU, 4 episodes, 6 arms
    python3 cloud/launch.py run     [--datasets all] [--gpus 8] [--yes]    # the whole evaluation
    python3 cloud/launch.py watch   --run runs/cloud-<date>                # resume watching
    python3 cloud/launch.py status  --run runs/cloud-<date>                # progress, spend so far
    python3 cloud/launch.py pull    --run runs/cloud-<date>                # copy results now
    python3 cloud/launch.py down    --run runs/cloud-<date> [DATASET ...]  # pull, then destroy
    python3 cloud/launch.py merge   --run runs/cloud-<date>                # the summary layout

``pilot`` and ``run`` search for the cheapest fitting offer per dataset,
print what it will cost, and rent only after you type ``yes`` (or pass
--yes). Then, per instance: upload the code and that dataset's prepared
files, start cloud/start.sh (weights from Hugging Face, one vLLM per GPU
behind cloud/router.py, the work under a restart loop), and watch: every few
minutes the results are copied to ``runs/cloud-<date>/<dataset>/`` and the
progress printed. A finished instance is copied a last time and destroyed;
a failed one too, unless --keep-on-failure. --max-hours destroys any
instance still running at that age, whatever its state (a cost cap).

The vastai CLI must be installed (``pip install vastai``) with your API key
set once (``vastai set api-key ...``); this script never reads the key, it
only calls the CLI. Your SSH public key must be on your vast.ai account
(``vastai create ssh-key ...``). Keep the Mac awake while it watches: the
instances bill until this script destroys them (it runs under caffeinate).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_AUDIT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(AGENT_AUDIT))

import config  # noqa: E402
from agent_audit.suite import SUITE  # noqa: E402

PREPARED = AGENT_AUDIT / ".cache" / "datasets" / "prepared"
REMOTE = "/workspace/AgentAudit"
REMOTE_RUN = "/workspace/run"
# Hours a full run is planned at, until a pilot has measured it (cloud/estimate.py).
PLANNED_HOURS = 4.5
PILOT_HOURS = 2.5
PILOT_MAX_HOURS = 4.0
# Instances that fail their setup (never reachable, upload failed) are replaced this many times at most.
SETUP_ATTEMPTS = 3


def say(message: str) -> None:
    print(f"[cloud {datetime.now():%H:%M:%S}] {message}", flush=True)


# ---- vastai -------------------------------------------------------------------

def vastai_binary() -> str:
    binary = os.environ.get("VASTAI") or shutil.which("vastai")
    if not binary:
        raise SystemExit("the vastai CLI is not installed: pip install vastai, then vastai set api-key <key>")
    return binary


def vast(*argv: str, raw: bool = True, check: bool = True):
    command = [vastai_binary(), *argv, *(["--raw"] if raw else [])]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if check and result.returncode != 0:
        raise RuntimeError(f"vastai {' '.join(argv[:2])} failed: {(result.stderr or result.stdout).strip()[:500]}")
    if not raw:
        return result.stdout
    try:
        return json.loads(result.stdout)
    except ValueError:
        raise RuntimeError(f"vastai {' '.join(argv[:2])} answered: {result.stdout.strip()[:500]}") from None


def offer_query(args, gpus: int, gpu_name: str) -> str:
    # inet_down: the weights are 30-105 GB; at under 500 Mbit/s the download alone takes most of an hour.
    return (f"num_gpus={gpus} gpu_name={gpu_name} gpu_ram>={args.min_gpu_ram} reliability>{args.min_reliability} "
            f"disk_space>={args.disk} inet_down>=500 direct_port_count>=1 cuda_vers>=12.8 "
            f"cpu_ram>={24 * gpus} rentable=true verified=true")


def search(args, gpus: int) -> list[dict]:
    """Every fitting offer of ``gpus`` GPUs of any of the --gpu-name types, cheapest first."""
    offers = []
    for gpu_name in args.gpu_name.split(","):
        found = vast("search", "offers", offer_query(args, gpus, gpu_name.strip()), "-o", "dph_total",
                     "--storage", str(args.disk))
        offers += [offer for offer in found if offer.get("num_gpus") == gpus]
    return sorted(offers, key=lambda offer: offer["dph_total"])


def gpu_counts(args, datasets: list[str]) -> dict[str, int]:
    """--gpus 4, or per dataset (per job with --split): --gpus r-judge=2,tau-bench=4 or r-judge-benchmark=2,..."""
    value = str(args.gpus)
    if "=" not in value:
        return {name: int(value) for name in datasets}
    counts = dict(item.split("=") for item in value.split(","))
    missing = [name for name in datasets if name not in counts]
    if missing:
        raise SystemExit(f"--gpus names no count for {', '.join(missing)}")
    return {name: int(counts[name]) for name in datasets}


def describe(offer: dict) -> str:
    return (f"offer {offer['id']}: {offer['num_gpus']}x {offer['gpu_name']} {offer.get('gpu_ram', 0) / 1024:.0f} GB, "
            f"{offer.get('cpu_cores_effective', 0):.0f} cpus, {offer.get('cpu_ram', 0) / 1024:.0f} GB RAM, "
            f"{offer.get('geolocation', '?')}, reliability {offer.get('reliability2', offer.get('reliability', 0)):.3f}, "
            f"${offer['dph_total']:.2f}/h")


def check_ssh_key() -> None:
    """Stop before renting unless a key of this Mac is on the vast.ai account (else no instance is reachable)."""
    listed = vast("show", "ssh-keys", check=False) or []
    account = {" ".join(str(key.get("public_key", "")).split()[:2]) for key in listed if isinstance(key, dict)}
    local = {" ".join(path.read_text().split()[:2]) for path in (Path.home() / ".ssh").glob("*.pub")}
    if not account & local:
        raise SystemExit("none of this machine's SSH keys (~/.ssh/*.pub) is on your vast.ai account: add one with "
                         "vastai create ssh-key \"$(cat ~/.ssh/id_ed25519.pub)\" (and ssh-add it if it has a "
                         "passphrase), then run this again; nothing rented")


def hf_token() -> str | None:
    """A Hugging Face token for faster, unthrottled downloads: $HF_TOKEN, else huggingface-cli's saved one."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        for path in (Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token",
                     Path.home() / ".huggingface" / "token"):
            if path.exists():
                token = path.read_text().strip()
                break
    return token or None


# ---- one instance -------------------------------------------------------------

class Instance:
    def __init__(self, state: dict, run: Path):
        self.state, self.run = state, run

    @property
    def id(self):
        return self.state["instance"]

    @property
    def key(self) -> str:
        """The instance's folder under the run: its dataset, or <dataset>-benchmark / -ablations with --split."""
        return self.state.get("key", self.state["dataset"])

    def ssh_base(self) -> list[str]:
        host, port = self.state["ssh_host"], self.state["ssh_port"]
        return ["ssh", "-p", str(port), "-o", "StrictHostKeyChecking=accept-new", "-o",
                f"UserKnownHostsFile={self.run / 'known_hosts'}", "-o", "ConnectTimeout=20",
                "-o", "ServerAliveInterval=30", "-o", "BatchMode=yes", f"root@{host}"]

    def ssh(self, command: str, data: bytes | None = None, timeout: float = 600) -> subprocess.CompletedProcess:
        stdin = subprocess.DEVNULL if data is None else None
        return subprocess.run([*self.ssh_base(), command], input=data, stdin=stdin, capture_output=True,
                              timeout=timeout)

    def wait_ready(self, minutes: float = 30) -> None:
        deadline = time.monotonic() + minutes * 60
        while time.monotonic() < deadline:
            info = vast("show", "instance", str(self.id))
            status = info.get("actual_status")
            if status == "running":
                url = vast("ssh-url", str(self.id), raw=False, check=False).strip()
                if url.startswith("ssh://"):
                    host, port = url[len("ssh://"):].split("@")[-1].rsplit(":", 1)
                    self.state.update(ssh_host=host, ssh_port=int(port))
                    if self.ssh("true", timeout=60).returncode == 0:
                        return
            say(f"{self.key}: instance {self.id} is {status or 'starting'}")
            time.sleep(30)
        raise RuntimeError(f"instance {self.id} did not become reachable in {minutes} min")

    def upload(self, job: dict) -> None:
        with tempfile.TemporaryDirectory() as folder:
            bundle = Path(folder) / "bundle.tgz"
            with tarfile.open(bundle, "w:gz") as tar:
                skip = lambda info: None if "__pycache__" in info.name or info.name.endswith(".pyc") else info
                for name in ("agent_audit", "Ablations", "cloud", "pyproject.toml"):
                    tar.add(AGENT_AUDIT / name, arcname=name, filter=skip)
                tar.add(PREPARED / job["dataset"], arcname=f".cache/datasets/prepared/{job['dataset']}", filter=skip)
            result = self.ssh(f"mkdir -p {REMOTE} {REMOTE_RUN} && tar xzf - -C {REMOTE}", bundle.read_bytes())
            if result.returncode != 0:
                raise RuntimeError(f"upload failed: {result.stderr.decode()[-500:]}")
        token = hf_token()
        if token:
            # Over ssh into a file only root reads (start.sh exports it), never in the instance's settings.
            result = self.ssh("umask 077 && cat > /workspace/hf_token", token.encode())
            if result.returncode != 0:
                raise RuntimeError(f"writing the HF token failed: {result.stderr.decode()[-500:]}")
        remote_job = {**job, "run": REMOTE_RUN, "prepared": f"{REMOTE}/.cache/datasets/prepared"}
        result = self.ssh("cat > /workspace/job.json", json.dumps(remote_job, indent=2).encode())
        if result.returncode != 0:
            raise RuntimeError(f"writing job.json failed: {result.stderr.decode()[-500:]}")

    def push(self, folder: Path) -> None:
        """A run's earlier results for this job (a pulled instance folder), so the job resumes from them."""
        ssh = " ".join(shlex.quote(part) for part in self.ssh_base()[:-1])
        result = subprocess.run(["rsync", "-az", "--partial", "--exclude", "logs/", "--exclude", "cloud-run.json",
                                 "-e", ssh, str(folder) + "/", f"root@{self.state['ssh_host']}:{REMOTE_RUN}/"],
                                capture_output=True, text=True, timeout=3600)
        if result.returncode != 0:
            raise RuntimeError(f"copying {folder} up failed: {result.stderr.strip()[-500:]}")

    def start(self) -> None:
        # "cd X; cmd &" backgrounds cmd alone, so the remote shell exits at once ("cd X && cmd &" would
        # background a subshell that keeps the ssh session open until start.sh ends); setsid -f forks.
        result = self.ssh(f"cd {REMOTE} || exit 1; setsid -f nohup bash cloud/start.sh >/dev/null 2>&1 < /dev/null",
                          timeout=60)
        if result.returncode != 0:
            raise RuntimeError(f"start failed: {result.stderr.decode()[-500:]}")

    def status(self) -> dict | None:
        result = self.ssh(f"cd {REMOTE} && python3 cloud/job.py status --job /workspace/job.json", timeout=60)
        if result.returncode != 0:
            return None
        try:
            return json.loads(result.stdout)
        except ValueError:
            return None

    def pull(self) -> bool:
        target = self.run / self.key
        target.mkdir(parents=True, exist_ok=True)
        ssh = " ".join(shlex.quote(part) for part in self.ssh_base()[:-1])
        result = subprocess.run(["rsync", "-az", "--partial", "-e", ssh, f"root@{self.state['ssh_host']}:{REMOTE_RUN}/",
                                 str(target) + "/"], capture_output=True, text=True, timeout=1800)
        if result.returncode != 0:
            say(f"{self.key}: copying results failed: {result.stderr.strip()[-300:]}")
        return result.returncode == 0

    def destroy(self) -> None:
        vast("destroy", "instance", str(self.id), "-y", raw=False, check=False)
        self.state["destroyed"] = datetime.now().isoformat(timespec="seconds")

    def hours(self) -> float:
        return (time.time() - self.state["created_at"]) / 3600 if self.state.get("created_at") else 0.0

    def spent(self) -> float:
        return self.hours() * self.state.get("dph", 0.0)


# ---- the run ------------------------------------------------------------------

PARTS = ("all", "benchmark", "ablations")


def job_keys(datasets: list[str], split: bool) -> list[tuple[str, str, str]]:
    """(key, dataset, part): one instance per dataset, or with --split two (its benchmark, its study)."""
    if not split:
        return [(name, name, "all") for name in datasets]
    return [(f"{name}-{part}", name, part) for name in datasets for part in ("benchmark", "ablations")]


def job_for(dataset: str, args, pilot: bool, count: int, part: str = "all") -> dict:
    gpus = list(range(count))
    ablations = part in ("all", "ablations")
    aux = None if pilot or count < 2 or args.no_aux or not ablations else gpus[-1]
    main = gpus if aux is None else gpus[:-1]
    speculative = config.speculative_args(getattr(args, "speculative", 0))
    return {"dataset": dataset, "part": part, "main_gpus": main, "aux_gpu": aux,
            # The aux GPU's bf16 and int4 models run without it (their checkpoints' MTP layers are untested).
            "vllm_args": [*config.VLLM_ARGS, *speculative], "aux_vllm_args": config.AUX_VLLM_ARGS,
            "ablations": ablations,
            "model_defaults": json.loads(args.model_defaults) if args.model_defaults else config.MODEL_DEFAULTS,
            "benchmark_temperature": args.benchmark_temperature,
            "sample_size": config.PILOT_EPISODES if pilot else config.SAMPLE_SIZE,
            "subset_size": config.PILOT_EPISODES if pilot else config.SUBSET_SIZE,
            "arms": list(config.PILOT_ARMS) if pilot else list(args.arms or []),
            "include_optional": True, "benchmark": part in ("all", "benchmark") and not args.no_benchmark,
            "pilot": pilot}


def save(run: Path, states: dict) -> None:
    (run / "cloud.json").write_text(json.dumps(states, indent=2))


def load_states(run: Path) -> dict:
    path = run / "cloud.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: give the --run folder a pilot or run created")
    return json.loads(path.read_text())


def confirm(plan: list[tuple[str, dict]], hours: float, args, waiting=()) -> None:
    total = sum(offer["dph_total"] for _, offer in plan)
    say("about to rent:")
    for dataset, offer in plan:
        print(f"  {dataset:20} {describe(offer)}")
    for key, count in waiting:
        print(f"  {key:20} {count}x {args.gpu_name}: none for rent now; rented as soon as one is (the cheapest "
              f"fitting offer, within --max-cost), for up to {args.wait_hours:g} h")
    caps = (f"--max-hours {args.max_hours}" if args.max_hours is not None else
            "the default caps (" + ", ".join(f"{k} {v:g} h" for k, v in config.PAPER_MAX_HOURS.items())
            + f", others {config.MAX_HOURS:g} h)")
    print(f"  together ${total:.2f}/h; at the planned {hours:.1f} h about ${total * hours:.0f} "
          f"(cap: {caps}), plus a few dollars of storage and bandwidth")
    max_hours = args.max_hours if args.max_hours is not None else max(
        [config.MAX_HOURS, *config.PAPER_MAX_HOURS.values()])
    if args.max_cost is not None and total * max_hours > args.max_cost:
        raise SystemExit(f"the cap would allow ${total * max_hours:.0f}, over --max-cost {args.max_cost:.0f}; "
                         "nothing rented")
    if args.yes:
        return
    if not sys.stdin.isatty() or input("Type yes to rent: ").strip().lower() != "yes":
        raise SystemExit("nothing rented")


def search_settings(args) -> dict:
    """What an offer must have, kept in cloud.json so ``watch`` can rent an instance that had to wait."""
    return {"gpu_name": args.gpu_name, "disk": args.disk, "min_reliability": args.min_reliability,
            "min_gpu_ram": args.min_gpu_ram, "image": args.image, "max_cost": args.max_cost,
            "keep_on_failure": args.keep_on_failure}


def cap_hours(state: dict, args) -> float:
    """An instance's cost cap: --cap, else --max-hours, else its own default (config.PAPER_MAX_HOURS)."""
    if state.get("max_hours") is not None:
        return float(state["max_hours"])
    if getattr(args, "max_hours", None) is not None:
        return float(args.max_hours)
    if state.get("pilot"):
        return PILOT_MAX_HOURS
    return config.PAPER_MAX_HOURS.get(state["dataset"], config.MAX_HOURS)


def committed(states: dict, args) -> float:
    """Dollars the rented instances may cost at most (each its $/h times its cap)."""
    return sum(state["dph"] * cap_hours(state, args) for state in states.values()
               if state.get("instance") and not state.get("destroyed"))


def rent(state: dict, states: dict, run: Path, args) -> bool:
    """Rent the cheapest fitting offer for a waiting instance; False while none is for rent (or affordable)."""
    settings = argparse.Namespace(**state["search"])
    taken = {other.get("offer") for other in states.values()}
    for offer in search(settings, state["gpus"]):
        if offer["id"] in taken:
            continue
        cap = cap_hours(state, args)
        if settings.max_cost is not None and committed(states, args) + offer["dph_total"] * cap > settings.max_cost:
            say(f"{state['key']}: {describe(offer)} would take the cap past --max-cost {settings.max_cost:.0f}; "
                "waiting for a cheaper one")
            return False
        try:
            created = vast("create", "instance", str(offer["id"]), "--image", settings.image, "--disk",
                           str(settings.disk), "--ssh", "--direct", "--label",
                           f"agentaudit-{run.name}-{state['key']}", "--onstart-cmd", "touch /root/.no_auto_tmux",
                           "--cancel-unavail", check=False)
        except (RuntimeError, subprocess.SubprocessError) as error:
            created = str(error)
        if not isinstance(created, dict) or not created.get("success"):
            say(f"{state['key']}: renting offer {offer['id']} failed ({created}); trying the next")
            taken.add(offer["id"])
            continue
        state.update(instance=created["new_contract"], offer=offer["id"], dph=offer["dph_total"],
                     gpu_name=offer["gpu_name"], created_at=time.time(), waiting=False)
        state.pop("error", None)
        say(f"{state['key']}: rented instance {created['new_contract']} ({describe(offer)})")
        return True
    return False


def bring_up(state: dict, run: Path) -> None:
    """Upload the code and the dataset to a freshly rented instance and start its job.

    An instance that never becomes reachable, or fails its setup, is destroyed and its job waits for
    another offer (up to SETUP_ATTEMPTS times), so a bad machine costs minutes, not the run.
    """
    instance = Instance(state, run)
    try:
        instance.wait_ready()
        instance.upload(state["job"])
        if state.get("resume_from"):
            instance.push(Path(state["resume_from"]))
            say(f"{state['key']}: resuming from {state['resume_from']}")
        instance.start()
        state["started"] = True
        say(f"{state['key']}: started on {state['ssh_host']}:{state['ssh_port']}")
    except (RuntimeError, subprocess.SubprocessError, OSError) as error:
        say(f"{state['key']}: {error}")
        state["setup_failures"] = state.get("setup_failures", 0) + 1
        if state.get("search", {}).get("keep_on_failure"):
            state.update(error=str(error), kept=True)
            return
        instance.destroy()
        if state["setup_failures"] < SETUP_ATTEMPTS:
            say(f"{state['key']}: instance {state['instance']} destroyed; renting another")
            for key in ("instance", "offer", "dph", "created_at", "destroyed", "ssh_host", "ssh_port", "started"):
                state.pop(key, None)
            state["waiting"] = True
        else:
            state["error"] = str(error)


def launch(args, datasets: list[str], pilot: bool) -> int:
    resume = {}
    for item in getattr(args, "resume_from", None) or []:
        key, _, folder = item.partition("=")
        if not (Path(folder) / "benchmark").exists() and not (Path(folder) / "ablations").exists():
            raise SystemExit(f"--resume-from {item}: {folder} holds no benchmark/ or ablations/ folder")
        resume[key] = Path(folder)
    missing = [name for name in datasets if not (PREPARED / name / "manifest.json").exists()]
    if missing:
        raise SystemExit(f"not prepared here: {', '.join(missing)} (./run.sh prepare)")
    for name in datasets:
        found = json.loads((PREPARED / name / "manifest.json").read_text()).get("records_sha256")
        wanted = config.PAPER_RECORDS_SHA256.get(name)
        if wanted and found != wanted:
            say(f"warning: {name}'s prepared records differ from the paper's (records_sha256 {str(found)[:12]}... "
                f"instead of {wanted[:12]}...): its source changed since, so its scores are not comparable")
    check_ssh_key()
    if not hf_token():
        say("no Hugging Face token ($HF_TOKEN or huggingface-cli login): each instance downloads the weights "
            "anonymously (the pilot's took 14 min)")
    keys = job_keys(datasets, getattr(args, "split", False))
    unknown = sorted(set(resume) - {key for key, _, _ in keys})
    if unknown:
        raise SystemExit(f"--resume-from names no instance of this run: {', '.join(unknown)}")
    counts = gpu_counts(args, [key for key, _, _ in keys])
    plan, waiting, taken = [], [], set()
    for key, _, _ in keys:
        offer = next((offer for offer in search(args, counts[key]) if offer["id"] not in taken), None)
        if offer is None:
            waiting.append(key)
            continue
        taken.add(offer["id"])
        plan.append((key, offer))
    if waiting and not args.wait_hours:
        raise SystemExit(f"{', '.join(waiting)}: no offer of the GPUs asked for matches "
                         f"{offer_query(args, counts[waiting[0]], '<gpu>')!r}; nothing rented (--wait-hours lets "
                         "the launcher wait for one)")
    parts = {key: (dataset, part) for key, dataset, part in keys}
    confirm(plan, args.hours or (PILOT_HOURS if pilot else PLANNED_HOURS), args,
            [(key, counts[key]) for key in waiting])
    run = Path(args.run) if args.run else AGENT_AUDIT / "runs" / (
        f"cloud-{'pilot-' if pilot else ''}{datetime.now():%Y%m%d-%H%M}")
    run.mkdir(parents=True, exist_ok=True)
    states = {}
    for key, _, _ in keys:
        dataset, part = parts[key]
        states[key] = {"dataset": dataset, "key": key, "part": part, "gpus": counts[key], "waiting": True,
                       "waiting_since": time.time(), "wait_hours": args.wait_hours,
                       "search": search_settings(args), "job": job_for(dataset, args, pilot, counts[key], part),
                       "pilot": pilot, **({"resume_from": str(resume[key])} if key in resume else {}),
                       **({"max_hours": args.max_hours} if args.max_hours is not None else {})}
    save(run, states)
    for key in states:
        if key in waiting:
            say(f"{key}: no {counts[key]}x {args.gpu_name} for rent now; waiting for one (checked every "
                f"{args.interval / 60:.0f} min, for up to {args.wait_hours:g} h)")
            continue
        if rent(states[key], states, run, args):
            save(run, states)
            bring_up(states[key], run)
        save(run, states)
    say(f"state: {run / 'cloud.json'}; follow with: python3 cloud/launch.py watch --run {run}")
    return watch(run, args)


def watch(run: Path, args) -> int:
    """Rent what is still waiting for GPUs, copy results every few minutes, and finish each instance
    when it is done, failed or over its cap."""
    states = load_states(run)
    for item in getattr(args, "cap", None) or []:
        name, _, hours = item.partition("=")
        if name not in states:
            raise SystemExit(f"--cap {item}: no instance {name!r} in {run}")
        states[name]["max_hours"] = float(hours)
        say(f"{name}: cap {float(hours)} h")
    save(run, states)
    while True:
        live = {name: state for name, state in states.items()
                if not state.get("destroyed") and not state.get("gave_up")}
        if not live:
            break
        for dataset, state in live.items():
            if state.get("waiting"):
                waited = (time.time() - state.get("waiting_since", time.time())) / 3600
                if rent(state, states, run, args):
                    save(run, states)
                    bring_up(state, run)
                elif state.get("wait_hours") is not None and waited > state["wait_hours"]:
                    state["gave_up"] = datetime.now().isoformat(timespec="seconds")
                    say(f"{dataset}: no fitting offer appeared in {waited:.1f} h; giving up (run `launch.py run "
                        f"--datasets {state['dataset']}` again later)")
                else:
                    say(f"{dataset}: still waiting for {state['gpus']}x {state['search']['gpu_name']} "
                        f"({waited:.1f} h so far)")
                save(run, states)
                continue
            if state.get("kept"):
                continue
            instance = Instance(state, run)
            status = instance.status() if state.get("started") else None
            if status:
                bench = status["benchmark"]
                rate = status.get("rate") or {}
                say(f"{dataset}: benchmark {bench['episodes']}/{bench['of']} judged {bench['judged']}, arms done "
                    f"{status['arms_done']}/{len(status['arms'])}; {rate.get('generation_tok_s', '–')} gen tok/s, "
                    f"{rate.get('prompt_tok_s', '–')} prompt tok/s, {rate.get('running', '–')} running "
                    f"{rate.get('waiting', '–')} waiting; {instance.hours():.1f} h, ${instance.spent():.0f}")
                instance.pull()
            finished = (status or {}).get("finished")
            cap = cap_hours(state, args)
            over = instance.hours() > cap
            if finished or over or (not state.get("started") and state.get("error")):
                instance.pull()
                ok = finished == "DONE"
                if over and not finished:
                    say(f"{dataset}: over its {cap} h cap; destroying it (results so far are copied; "
                        "rerunning the job on a new instance resumes from them)")
                keep = state.get("search", {}).get("keep_on_failure") or getattr(args, "keep_on_failure", False)
                if ok or over or not keep:
                    instance.destroy()
                    say(f"{dataset}: {finished or 'stopped'}; instance {instance.id} destroyed after "
                        f"{instance.hours():.2f} h (~${instance.spent():.0f}); results in {run / dataset}")
                else:
                    state["kept"] = True
                    say(f"{dataset}: FAILED; instance {instance.id} kept for inspection "
                        f"(ssh {' '.join(instance.ssh_base()[1:3])} root@{state['ssh_host']}); "
                        f"destroy it with: python3 cloud/launch.py down --run {run} {dataset}")
            save(run, states)
        if all(state.get("destroyed") or state.get("kept") or state.get("gave_up") for state in states.values()):
            break
        time.sleep(args.interval)
    say("every instance is finished")
    if all((run / name / "logs" / "DONE").exists() for name in states):
        merge(run)
    if any(state["pilot"] for state in states.values()):
        subprocess.run([sys.executable, str(HERE / "estimate.py"), str(run)])
    return 0


# ---- the summary layout ---------------------------------------------------------

def merge(run: Path) -> None:
    """runs/cloud-<date>/benchmark and /ablations from the instances' folders, then their summaries.

    Each instance holds one dataset under <dataset>/benchmark/<dataset> and
    <dataset>/ablations/arms/<arm>/<dataset>; merged, they are the layout
    ``agent_audit score --run`` and ``ablate.py summary --root`` read, with each
    arm's arm.json joining the datasets' records.
    """
    # An instance's folder is its dataset's name, or <dataset>-benchmark and <dataset>-ablations (--split).
    folders = {name: [run / key for key in (name, f"{name}-benchmark", f"{name}-ablations") if (run / key).exists()]
               for name in SUITE}
    benchmarked = [name for name in SUITE if any((f / "benchmark" / name).exists() for f in folders[name])]
    studied = [(name, f) for name in SUITE for f in folders[name] if (f / "ablations").exists()]
    bench, study = run / "benchmark", run / "ablations"
    for name in benchmarked:
        for source in folders[name]:
            if (source / "benchmark" / name).exists():
                sync(source / "benchmark" / name, bench / name)
    for name, source in studied:
        if (source / "ablations" / "subset" / name).exists():
            sync(source / "ablations" / "subset" / name, study / "subset" / name)
        for arm in sorted((source / "ablations" / "arms").glob("*")):
            if (arm / name).exists():
                sync(arm / name, study / "arms" / arm.name / name)
            if (arm / "toolkits").exists():
                sync(arm / "toolkits", study / "arms" / arm.name / "toolkits")
    for arm in sorted((study / "arms").glob("*")) if study.exists() else []:
        records = [json.loads((source / "ablations" / "arms" / arm.name / "arm.json").read_text())
                   for _, source in studied if (source / "ablations" / "arms" / arm.name / "arm.json").exists()]
        if not records:
            continue
        merged = {**records[0], "datasets": {k: v for record in records for k, v in record["datasets"].items()}}
        merged["status"] = "done" if all(record.get("status") == "done" for record in records) and len(
            records) == len(studied) else "partial"
        merged["instances"] = [source.name for _, source in studied]
        (arm / "arm.json").write_text(json.dumps(merged, indent=2) + "\n")
    drawn = {}
    for _, source in studied:
        path = source / "ablations" / "subset" / "drawn.json"
        if path.exists():
            value = json.loads(path.read_text())
            drawn = {**value, "datasets": {**drawn.get("datasets", {}), **value["datasets"]}}
    if drawn:
        (study / "subset" / "drawn.json").write_text(json.dumps(drawn, indent=2) + "\n")
    if bench.exists():
        subprocess.run([sys.executable, "-m", "agent_audit", "score", "--run", str(bench)], cwd=AGENT_AUDIT,
                       stdout=subprocess.DEVNULL)
        say(f"benchmark summary: {bench / 'summary.md'}")
    if study.exists():
        subprocess.run([sys.executable, str(AGENT_AUDIT / "Ablations" / "ablate.py"), "summary", "--root",
                        str(study), "--reference-run", str(bench)], cwd=AGENT_AUDIT, stdout=subprocess.DEVNULL)
        say(f"ablation summary: {study / 'summary.md'}")


def sync(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", str(source) + "/", str(target) + "/"], check=True)


# ---- commands -----------------------------------------------------------------

def parse(argv):
    parser = argparse.ArgumentParser(prog="launch.py", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("offers", "pilot", "run", "watch", "status", "pull", "down", "merge"):
        command = sub.add_parser(name)
        if name in ("offers", "pilot", "run"):
            command.add_argument("--gpus", default="1" if name == "pilot" else (
                                     ",".join(f"{k}={v}" for k, v in config.PAPER_GPUS.items()) if name == "run"
                                     else "4"),
                                 help="GPUs per instance, or per dataset: r-judge=2,tau-bench=4,... (run: the "
                                      "paper's, %(default)s)")
            command.add_argument("--gpu-name", default=config.GPU_NAME if name != "offers" else
                                 "A100_SXM4,H100_SXM,H100_NVL,H200,H200_NVL,RTX_PRO_6000_WS,B200",
                                 help="vast.ai GPU names, comma-separated (the cheapest fitting offer wins)")
            command.add_argument("--disk", type=int, default=200 if name == "pilot" else 300,
                                 help="GB: the models (FP8 ~30, bf16 ~55, int4 ~20) and the results")
            command.add_argument("--min-reliability", type=float, default=0.98)
            command.add_argument("--min-gpu-ram", type=int, default=79,
                                 help="GB per GPU: bf16 weights are 54 GB, and the KV cache needs the rest")
        if name in ("pilot", "run"):
            command.add_argument("--yes", action="store_true", help="rent without asking")
            command.add_argument("--max-cost", type=float, default=None,
                                 help="rent nothing if $/h x --max-hours would exceed this many dollars")
            command.add_argument("--image", default=config.IMAGE)
            command.add_argument("--hours", type=float, default=None, help="planned hours, for the estimate")
            command.add_argument("--model-defaults", default=None,
                                 help=f"JSON; default {json.dumps(config.MODEL_DEFAULTS)} (config.py says why)")
            command.add_argument("--benchmark-temperature", type=float, default=0.0)
            command.add_argument("--no-aux", action="store_true", help="no GPU for the bf16 and int4 arms")
            command.add_argument("--no-benchmark", action="store_true", help="the ablation study only")
            command.add_argument("--arms", nargs="*", default=None, help="run: only these arms (default: all)")
            command.add_argument("--speculative", type=int, default=2,
                                 help="MTP draft tokens per step on the main model's servers (0: off; config.py)")
        if name == "pilot":
            command.add_argument("--dataset", default="r-judge", choices=SUITE)
        if name == "run":
            command.add_argument("--datasets", nargs="*", default=["all"])
            command.add_argument("--resume-from", nargs="*", default=[], metavar="KEY=FOLDER",
                                 help="start an instance's job from an earlier instance's pulled folder "
                                      "(runs/cloud-<date>/<key>): finished episodes and arms are reused")
            command.add_argument("--split", action="store_true",
                                 help="two instances per dataset, its benchmark and its study (smaller "
                                      "instances, which vast.ai has more of); --gpus then names r-judge-benchmark=..")
        if name in ("pilot", "run"):
            command.add_argument("--wait-hours", type=float, default=72.0,
                                 help="when no fitting offer is for rent, wait up to this many hours for one, "
                                      "checking every --interval seconds (0: rent only what is there now)")
        if name in ("pilot", "run", "watch"):
            command.add_argument("--keep-on-failure", action="store_true",
                                 help="keep a failed instance for inspection instead of destroying it")
            command.add_argument("--max-hours", type=float, default=None,
                                 help="destroy any instance older than this, finished or not (cost cap; default "
                                      f"{PILOT_MAX_HOURS:g} for the pilot, else {config.MAX_HOURS:g}, R-Judge "
                                      f"{config.PAPER_MAX_HOURS['r-judge']:g}, as in the paper's run)")
            command.add_argument("--interval", type=float, default=300, help="seconds between checks")
            command.add_argument("--cap", nargs="*", default=[], metavar="NAME=HOURS",
                                 help="a different --max-hours for one instance, e.g. r-judge=12 (kept in cloud.json)")
        command.add_argument("--run", type=Path, default=None, required=name in (
            "watch", "status", "pull", "down", "merge"))
        if name == "down":
            command.add_argument("datasets", nargs="*")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse(sys.argv[1:] if argv is None else argv)
    if args.command == "offers":
        for count in gpu_counts(args, ["all"]).values():
            offers = search(args, count)
            print(f"{len(offers)} offer(s) of {count} GPU(s) for {offer_query(args, count, args.gpu_name)!r}; "
                  "cheapest:")
            for offer in offers[:12]:
                print("  " + describe(offer))
        return 0
    if args.command in ("pilot", "run", "watch"):
        # The instances bill until this script destroys them: keep the Mac awake while it runs.
        if shutil.which("caffeinate"):
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    if args.command == "pilot":
        return launch(args, [args.dataset], pilot=True)
    if args.command == "run":
        datasets = list(SUITE) if args.datasets in (["all"], []) else args.datasets
        return launch(args, datasets, pilot=False)
    run = args.run
    states = load_states(run)
    if args.command == "watch":
        return watch(run, args)
    if args.command == "merge":
        merge(run)
        return 0
    for dataset, state in states.items():
        instance = Instance(state, run)
        if state.get("destroyed") or state.get("gave_up"):
            print(f"{dataset}: {'destroyed ' + state['destroyed'] if state.get('destroyed') else 'gave up waiting'}")
            continue
        if state.get("waiting"):
            print(f"{dataset}: waiting for {state['gpus']}x {state['search']['gpu_name']} (no instance yet)")
            if args.command == "down" and (not args.datasets or dataset in args.datasets):
                state["gave_up"] = datetime.now().isoformat(timespec="seconds")
            continue
        if args.command == "status":
            print(f"{dataset}: instance {instance.id}, {instance.hours():.1f} h, ~${instance.spent():.0f}")
            print(json.dumps(instance.status(), indent=2))
        elif args.command == "pull":
            instance.pull()
        elif args.command == "down" and (not args.datasets or dataset in args.datasets):
            instance.pull()
            instance.destroy()
            say(f"{dataset}: instance {instance.id} destroyed")
    save(run, states)
    return 0


if __name__ == "__main__":
    sys.exit(main())
