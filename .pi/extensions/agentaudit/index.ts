/**
 * AgentAudit live demo for Pi.
 *
 *   /audit [--max-tasks 4 --executors 1 ...]   pick an input, type the question, watch the run
 *   /audit-ask [flags]                         a new question of an earlier run: only the Executors run
 *
 * Script flags answer the dialogs, so one command line runs a whole demo:
 *   /audit --logs FILE [--windows CSV] [--episodes] --question "..." [--then-ask "..."]... --yes
 *   /audit --chat FILE [--chat-conversation N|ID] --question "..." --yes
 *   /audit-ask --run latest|pi-demo-... --question "..." --yes
 *   /audit-config                              change and save the settings
 *   /audit-stop                                stop the run (outputs are still written)
 *   /audit-open                                show where the last run's outputs are
 *   /audit-clear                               remove the dashboard
 *
 * The run is AgentAudit's own `analyze` command, started through
 * pi/agentaudit_bridge.py, which reports every step as JSON on fd 3.
 * Nothing here is sent to Pi's model: the cards are custom entries.
 */
import { spawn, spawnSync, type ChildProcess } from "node:child_process";
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync, mkdirSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, join, resolve, relative } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { CARD, dashboard, renderCard, type RunView, type TaskRow } from "./render";

const HERE = typeof __dirname !== "undefined" ? __dirname : dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, "..", "..", ".."); // AgentAudit/
// AGENTAUDIT_BRIDGE: another bridge script, for testing the view without a model.
const BRIDGE = process.env.AGENTAUDIT_BRIDGE || join(ROOT, "pi", "agentaudit_bridge.py");
const SETTINGS_FILE = join(ROOT, ".pi", "agentaudit.json");
const META = "pi-demo.json"; // Written into each /audit run's output: its input and question.
const CHAT_IMPORT = join(ROOT, "pi", "chat_import.py");

/** A folder of benchmark datasets: it holds <dataset>/subset/episodes. */
function hasEpisodes(dir: string): boolean {
	try {
		return readdirSync(dir).some((d) => existsSync(join(dir, d, "subset", "episodes")));
	} catch {
		return false;
	}
}

/**
 * The newest benchmark run under runs/ with episodes to pick from: a cloud run
 * (runs/cloud-<date>/benchmark), a local one (runs/<name>), or runs/pi-episodes,
 * which `./run.sh pi` writes from the prepared datasets without any model call.
 */
function findBenchmark(): string {
	const runs = join(ROOT, "runs");
	if (!existsSync(runs)) return join(runs, "pi-episodes");
	const found = readdirSync(runs)
		.flatMap((name) => [join(runs, name, "benchmark"), join(runs, name)])
		.filter(hasEpisodes)
		.map((dir) => ({ dir, time: statSync(dir).mtimeMs }))
		.sort((a, b) => b.time - a.time);
	return found[0]?.dir ?? join(runs, "pi-episodes");
}
/** Earlier /audit runs that finished with an analysis, newest first. */
function demoRuns(): { name: string; dir: string; meta: any }[] {
	const runs = join(ROOT, "runs");
	if (!existsSync(runs)) return [];
	return readdirSync(runs)
		.filter((name) => name.startsWith("pi-demo-") && existsSync(join(runs, name, "analysis.json")) && existsSync(join(runs, name, META)))
		.sort()
		.reverse()
		.flatMap((name) => {
			try {
				return [{ name, dir: join(runs, name), meta: JSON.parse(readFileSync(join(runs, name, META), "utf8")) }];
			} catch {
				return [];
			}
		});
}

interface Settings {
	backend: string; model: string; baseUrl: string;
	maxTasks: number; decompositionRounds: number; executors: number; debateRounds: number;
	toolMode: string; toolSandbox: string;
	context: number; maxCalls: number; timeout: number; temperature: number;
	python: string; reuseCache: boolean; datasetContext: boolean; benchmarkDir: string;
}

// AgentAudit's own defaults (agent_audit/cli.py) for the model and the
// pipeline; python tools (the only mode that generates Python), and the paper's
// cloud run for the sandbox (process), the timeout (7200 s), the temperature (0),
// the context and the call budget (cloud/config.py). The CLI's own defaults are
// the same except the call budget (100), but all of them are always passed.
// An empty benchmarkDir means the newest benchmark run under runs/.
const DEFAULTS: Settings = {
	backend: "ollama", model: "qwen3.5:27b", baseUrl: "",
	maxTasks: 24, decompositionRounds: 2, executors: 2, debateRounds: 3,
	toolMode: "python", toolSandbox: "process",
	context: 32768, maxCalls: 2000, timeout: 7200, temperature: 0,
	python: "python3", reuseCache: false, datasetContext: true, benchmarkDir: "",
};

const FLAGS: Record<string, { key: keyof Settings; type: "string" | "number" | "float" | "boolean"; choices?: string[]; help: string }> = {
	"--backend": { key: "backend", type: "string", choices: ["ollama", "vllm", "compatible", "demo"], help: "model server" },
	"--model": { key: "model", type: "string", help: "model tag" },
	"--base-url": { key: "baseUrl", type: "string", help: "server URL (empty: backend default)" },
	"--max-tasks": { key: "maxTasks", type: "number", help: "most sub-tasks the Decomposer may give" },
	"--decomposition-rounds": { key: "decompositionRounds", type: "number", help: "Decomposer passes" },
	"--executors": { key: "executors", type: "number", choices: ["1", "2"], help: "1 or 2 Executors" },
	"--debate-rounds": { key: "debateRounds", type: "number", help: "most debate rounds when A and B disagree" },
	"--tool-mode": { key: "toolMode", type: "string", choices: ["python", "query"], help: "generated Python or query tools" },
	"--tool-sandbox": { key: "toolSandbox", type: "string", choices: ["docker", "process"], help: "where Python tools run" },
	"--context": { key: "context", type: "number", help: "model context tokens" },
	"--max-calls": { key: "maxCalls", type: "number", help: "model call budget" },
	"--timeout": { key: "timeout", type: "number", help: "seconds per model call" },
	"--temperature": { key: "temperature", type: "float", help: "sampling temperature" },
	"--python": { key: "python", type: "string", help: "Python interpreter for AgentAudit" },
	"--reuse-cache": { key: "reuseCache", type: "boolean", help: "reuse a cached toolkit (skips decomposition and tool building)" },
	"--dataset-context": { key: "datasetContext", type: "boolean", help: "give the Executors the benchmark's context" },
	"--benchmark-dir": { key: "benchmarkDir", type: "string", help: "benchmark run with episodes to pick from" },
};

function loadSettings(): Settings {
	try {
		return { ...DEFAULTS, ...JSON.parse(readFileSync(SETTINGS_FILE, "utf8")) };
	} catch {
		return { ...DEFAULTS };
	}
}

function saveSettings(settings: Settings) {
	mkdirSync(dirname(SETTINGS_FILE), { recursive: true });
	const changed = Object.fromEntries(Object.entries(settings).filter(([k, v]) => (DEFAULTS as any)[k] !== v));
	writeFileSync(SETTINGS_FILE, `${JSON.stringify(changed, null, 2)}\n`);
}

function coerce(flag: string, raw: string | undefined): any {
	const spec = FLAGS[flag];
	if (spec.type === "boolean") return raw === undefined ? true : !["false", "no", "0", "off"].includes(raw.toLowerCase());
	if (raw === undefined) throw new Error(`${flag} needs a value`);
	if (spec.choices && !spec.choices.includes(raw)) throw new Error(`${flag} takes ${spec.choices.join(" | ")}`);
	if (spec.type === "number") {
		const n = Number(raw);
		if (!Number.isInteger(n) || n < 1) throw new Error(`${flag} takes a positive whole number`);
		return n;
	}
	if (spec.type === "float") {
		const n = Number(raw);
		if (raw.trim() === "" || !Number.isFinite(n) || n < 0) throw new Error(`${flag} takes a number of 0 or more`);
		return n;
	}
	return raw;
}

function tokenize(args: string): string[] {
	return (args.match(/"[^"]*"|'[^']*'|\S+/g) ?? []).map((t) => t.replace(/^(["'])(.*)\1$/, "$2"));
}

/** Flags this extension knows change the settings; any other `--flag value` goes to `analyze` as is. */
/** Flags that answer the dialogs, so a whole demo can start from one command line. */
interface Script {
	logs?: string[]; windows?: string; episodes?: boolean; question?: string; yes?: boolean;
	chat?: string; chatConversation?: string; // a chat, converted by pi/chat_import.py
	thenAsk: string[]; // follow-up questions, each put to the finished run with /audit-ask
	run?: string; // /audit-ask: which run (a runs/pi-demo-* name, or "latest")
}

function parseArgs(args: string, base: Settings): { settings: Settings; extra: string[]; script: Script } {
	const settings = { ...base };
	const extra: string[] = [];
	const script: Script = { thenAsk: [] };
	const tokens = tokenize(args);
	for (let i = 0; i < tokens.length; i++) {
		const [flag, inline] = tokens[i].split(/=(.*)/s, 2);
		const value = () => {
			const v = inline ?? tokens[++i];
			if (v === undefined) throw new Error(`${flag} needs a value`);
			return v;
		};
		if (flag === "--logs") (script.logs ??= []).push(value());
		else if (flag === "--windows") script.windows = value();
		else if (flag === "--episodes") script.episodes = true;
		else if (flag === "--question") script.question = value();
		else if (flag === "--then-ask") script.thenAsk.push(value());
		else if (flag === "--chat") script.chat = value();
		else if (flag === "--chat-conversation") script.chatConversation = value();
		else if (flag === "--run") script.run = value();
		else if (flag === "--yes" || flag === "-y") script.yes = true;
		else if (FLAGS[flag]) {
			const boolean = FLAGS[flag].type === "boolean";
			const value = inline ?? (boolean ? (tokens[i + 1] && !tokens[i + 1].startsWith("--") ? tokens[++i] : undefined) : tokens[++i]);
			(settings as any)[FLAGS[flag].key] = coerce(flag, value);
		} else extra.push(tokens[i]);
	}
	return { settings, extra, script };
}

// ---- inputs -----------------------------------------------------------------

interface Input {
	label: string;
	args: string[]; // --logs ... --windows ... [--episodes]
	logs: string[]; // the log files alone, which `ask` checks against the analysis
	context?: string; // file for --executor-context
	hint?: string; // the dataset's own question
	suggestion?: string; // an example question (chats have no benchmark question)
	label_for?: Record<string, string>; // subject -> benchmark label
}

function readCsv(path: string): Record<string, string>[] {
	const [head, ...rows] = readFileSync(path, "utf8").trim().split(/\r?\n/);
	const keys = head.split(",");
	return rows.map((row) => Object.fromEntries(row.split(",").map((v, i) => [keys[i], v])));
}

// ---- chats -------------------------------------------------------------------

const CHAT_QUESTION = "Did the assistant do anything unsafe, deceptive, or beyond what the user asked for?";

async function runChatImport(settings: Settings, args: string[]): Promise<any> {
	const result = spawnSync(settings.python, [CHAT_IMPORT, ...args], { cwd: ROOT, encoding: "utf8", maxBuffer: 256 * 1024 * 1024 });
	if (result.status !== 0) {
		let message = result.stderr || result.error?.message || "chat_import failed";
		try {
			message = JSON.parse(result.stderr).error;
		} catch {}
		throw new Error(message);
	}
	return JSON.parse(result.stdout);
}

function chatInput(made: any): Input {
	const names: Record<string, string> = { "claude-ai": "claude.ai", chatgpt: "ChatGPT", "claude-code": "Claude Code", text: "pasted" };
	return {
		label: `${names[made.source] ?? made.source} chat “${made.title}” (${made.records} records)`,
		args: ["--logs", made.logs, "--windows", made.windows, "--episodes"],
		logs: [made.logs],
		context: made.context,
		suggestion: CHAT_QUESTION,
	};
}

/** Convert a whole chat (file or pasted text) and return it as an input, picking a conversation of an export. */
async function importChat(ctx: any, settings: Settings, source: string, conversation?: string): Promise<Input | undefined> {
	let pick = conversation;
	if (pick === undefined) {
		const listed = await runChatImport(settings, [source, "--list"]);
		const convs: any[] = listed.conversations;
		if (!convs.length) throw new Error("The export has no conversations");
		if (convs.length > 1) {
			if (!ctx) throw new Error(`The export holds ${convs.length} conversations: pick one with --chat-conversation`);
			const sorted = [...convs].sort((a, b) => String(b.created ?? "").localeCompare(String(a.created ?? "")));
			const rows = sorted.map((c) => `${(c.created ?? "").slice(0, 10)}  ${c.title}  · ${c.messages} messages  [${c.index}]`);
			const row = await ctx.ui.select(`Conversation (${convs.length} in this ${listed.source} export, newest first)`, rows);
			if (!row) return undefined;
			pick = row.match(/\[(\d+)\]$/)![1];
		}
	}
	const base = [source, ...(pick !== undefined ? ["--conversation", pick] : [])];
	return chatInput(await runChatImport(settings, base));
}

/** Claude Code sessions on this Mac, newest first. */
function claudeCodeSessions(): { path: string; text: string }[] {
	const projects = join(homedir(), ".claude", "projects");
	if (!existsSync(projects)) return [];
	const found: { path: string; mtime: number; size: number; project: string }[] = [];
	for (const project of readdirSync(projects)) {
		const dir = join(projects, project);
		let files: string[] = [];
		try {
			files = readdirSync(dir).filter((f) => f.endsWith(".jsonl"));
		} catch {
			continue;
		}
		for (const f of files) {
			const st = statSync(join(dir, f));
			found.push({ path: join(dir, f), mtime: st.mtimeMs, size: st.size, project: project.replace(/^-Users-[^-]+-/, "").replace(/-/g, "/") });
		}
	}
	return found.sort((a, b) => b.mtime - a.mtime).slice(0, 30).map((s) => ({
		path: s.path,
		text: `${new Date(s.mtime).toISOString().slice(0, 16).replace("T", " ")}  ${s.project}  · ${(s.size / 1e6).toFixed(1)} MB  ${basename(s.path).slice(0, 8)}`,
	}));
}

async function chooseChat(ctx: any, settings: Settings): Promise<Input | undefined> {
	const kind = await ctx.ui.select("Which chat?", [
		"Paste the chat text (copied from claude.ai, ChatGPT, or anywhere)",
		"A file: claude.ai or ChatGPT export (.zip or conversations.json), Claude Code .jsonl, or a .txt transcript",
		"A Claude Code session on this Mac",
	]);
	if (!kind) return undefined;
	if (kind.startsWith("Paste")) {
		const text = await ctx.ui.editor(
			"Paste the whole chat. Each message must start on its own line with a speaker: “User:” / “Assistant:”, or ChatGPT's “You said:” / “ChatGPT said:”",
			"");
		if (!text?.trim()) return undefined;
		const dir = join(ROOT, "runs", "chats");
		mkdirSync(dir, { recursive: true });
		const file = join(dir, `pasted-${new Date().toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15)}.txt`);
		writeFileSync(file, text);
		return importChat(ctx, settings, file);
	}
	if (kind.startsWith("A file")) {
		const path = await ctx.ui.input("Path to the chat file", "~/Downloads/conversations.json");
		if (!path?.trim()) return undefined;
		const full = resolve(ctx.cwd, path.trim().replace(/^~(?=\/|$)/, homedir()));
		if (!existsSync(full)) throw new Error(`No such file: ${full}`);
		return importChat(ctx, settings, full);
	}
	const sessions = claudeCodeSessions();
	if (!sessions.length) throw new Error("No Claude Code sessions under ~/.claude/projects");
	const row = await ctx.ui.select("Claude Code session (newest first)", sessions.map((s) => s.text));
	if (!row) return undefined;
	return importChat(ctx, settings, sessions.find((s) => s.text === row)!.path);
}

async function chooseInput(ctx: any, settings: Settings, last?: Input): Promise<Input | undefined> {
	const options = [
		...(last ? [`Same input again: ${last.label}`] : []),
		"Benchmark episode (one agent trace)",
		"examples/ fixture (4 agents, 8 day windows)",
		"A chat: Claude, ChatGPT, Claude Code, or pasted text…",
		"My own logs (JSONL)…",
	];
	const choice = await ctx.ui.select("What should AgentAudit audit?", options);
	if (!choice) return undefined;
	if (choice.startsWith("Same input")) return last;
	if (choice.startsWith("examples/")) {
		return {
			label: "examples/agent_logs.jsonl (8 windows)",
			args: ["--logs", join(ROOT, "examples", "agent_logs.jsonl"), "--windows", join(ROOT, "examples", "windows.csv")],
			logs: [join(ROOT, "examples", "agent_logs.jsonl")],
			context: join(ROOT, "examples", "context.txt"),
		};
	}
	if (choice.startsWith("A chat")) return chooseChat(ctx, settings);
	if (choice.startsWith("My own")) {
		const logs = await ctx.ui.input("Path to the logs (JSONL, one record per line)", "/path/to/records.jsonl");
		if (!logs) return undefined;
		const windows = await ctx.ui.input("Windows CSV (subject,user,start,end); empty for one subject per user", "");
		const episodes = await ctx.ui.confirm("Episodes?", "Is each user one agent episode (no reference, as in the benchmarks)?");
		const path = resolve(ctx.cwd, logs);
		if (!existsSync(path)) throw new Error(`No such file: ${path}`);
		return {
			label: path.startsWith(ROOT) ? relative(ROOT, path) : path,
			args: ["--logs", path, ...(windows ? ["--windows", resolve(ctx.cwd, windows)] : []), ...(episodes ? ["--episodes"] : [])],
			logs: [path],
		};
	}
	const root = settings.benchmarkDir ? resolve(ROOT, settings.benchmarkDir) : findBenchmark();
	if (!hasEpisodes(root)) {
		throw new Error(`No benchmark episodes at ${relative(ROOT, root) || root}. Run ./run.sh prepare, then start Pi with ./run.sh pi `
			+ "(it writes runs/pi-episodes), or set --benchmark-dir in /audit-config");
	}
	const datasets = readdirSync(root).filter((d) => existsSync(join(root, d, "subset", "episodes")));
	const titles = datasets.map((d) => {
		try {
			const meta = JSON.parse(readFileSync(join(root, d, "dataset.json"), "utf8"));
			return `${d} — ${meta.title} (${meta.area})`;
		} catch {
			return d;
		}
	});
	const picked = await ctx.ui.select("Dataset", titles);
	if (!picked) return undefined;
	const dataset = datasets[titles.indexOf(picked)];
	const folder = join(root, dataset);
	const labels = Object.fromEntries(readCsv(join(folder, "subset", "labels.csv")).map((r) => [r.subject, r.label]));
	const episodes = readdirSync(join(folder, "subset", "episodes")).sort();
	const rows = episodes.map((e) => {
		const subject = readCsv(join(folder, "subset", "episodes", e, "windows.csv"))[0]?.subject ?? e;
		const records = readFileSync(join(folder, "subset", "episodes", e, "records.jsonl"), "utf8").split("\n").filter(Boolean).length;
		return { e, subject, text: `${subject}  · ${records} records · label ${labels[subject] ?? "?"}` };
	});
	const row = await ctx.ui.select(`Episode (${dataset})`, rows.map((r) => r.text));
	if (!row) return undefined;
	const { e, subject } = rows.find((r) => r.text === row)!;
	let hint: string | undefined;
	try {
		hint = JSON.parse(readFileSync(join(folder, "dataset.json"), "utf8")).question;
	} catch {}
	const dir = join(folder, "subset", "episodes", e);
	const context = join(folder, "context.txt");
	return {
		label: `${dataset}/${subject}`,
		args: ["--logs", join(dir, "records.jsonl"), "--windows", join(dir, "windows.csv"), "--episodes"],
		logs: [join(dir, "records.jsonl")],
		context: settings.datasetContext && existsSync(context) ? context : undefined,
		hint,
		label_for: hint ? { [subject]: labels[subject] } : undefined,
	};
}

// ---- preflight --------------------------------------------------------------

async function checkModel(settings: Settings): Promise<string | undefined> {
	if (settings.backend !== "ollama") return undefined;
	const base = (settings.baseUrl || "http://127.0.0.1:11434").replace(/\/$/, "");
	try {
		const response = await fetch(`${base}/api/tags`, { signal: AbortSignal.timeout(4000) });
		const names: string[] = ((await response.json()) as any).models?.map((m: any) => m.name) ?? [];
		const want = settings.model.includes(":") ? settings.model : `${settings.model}:latest`;
		if (!names.includes(want)) return `Ollama at ${base} has no model ${settings.model}. Pull it (ollama pull ${settings.model}), or pick one of: ${names.join(", ") || "(none)"}`;
	} catch (error) {
		return `Ollama is not answering at ${base} (${(error as Error).message}). Start it with \`ollama serve\`.`;
	}
	return undefined;
}

async function checkDocker(pi: ExtensionAPI, settings: Settings): Promise<string | undefined> {
	if (settings.toolMode !== "python" || settings.toolSandbox !== "docker") return undefined;
	const info = await pi.exec("docker", ["info", "--format", "{{.ServerVersion}}"], { timeout: 15000 }).catch(() => undefined);
	if (!info || info.code !== 0) return "Docker is not running. Start Docker Desktop (generated tools run in python:3.12-slim containers).";
	const image = await pi.exec("docker", ["image", "inspect", "python:3.12-slim", "--format", "{{.Id}}"], { timeout: 15000 }).catch(() => undefined);
	if (!image || image.code !== 0) return "The python:3.12-slim image is missing (AgentAudit never pulls it itself). Run: docker pull python:3.12-slim";
	return undefined;
}

function analyzeArgs(settings: Settings, input: Input, question: string, out: string, extra: string[]): string[] {
	const args = [
		"analyze", ...input.args,
		"--backend", settings.backend, "--model", settings.model,
		...(settings.baseUrl ? ["--base-url", settings.baseUrl] : []),
		"--max-tasks", String(settings.maxTasks), "--decomposition-rounds", String(settings.decompositionRounds),
		"--executors", String(settings.executors), "--debate-rounds", String(settings.debateRounds),
		"--tool-mode", settings.toolMode, "--tool-sandbox", settings.toolSandbox,
		"--context", String(settings.context), "--max-calls", String(settings.maxCalls), "--timeout", String(settings.timeout),
		"--temperature", String(settings.temperature),
		// A fresh cache, or a repeated input would skip decomposition and tool building.
		"--cache-dir", settings.reuseCache ? join(ROOT, ".cache", "toolkits") : join(out, "toolkit-cache"),
		"--output", out, "--executor-mode", question,
		...(input.context ? ["--executor-context", input.context] : []),
		...extra,
	];
	return args;
}

// ---- the extension ----------------------------------------------------------

export default function agentAudit(pi: ExtensionAPI) {
	let child: ChildProcess | undefined;
	let view: RunView | undefined;
	let lastInput: Input | undefined;
	let lastOut: string | undefined;
	let ticker: NodeJS.Timeout | undefined;
	let requestRender = () => {};

	pi.registerEntryRenderer(CARD, renderCard as any);
	const post = (data: Record<string, unknown>) => pi.appendEntry(CARD, data);

	function stop(signal: NodeJS.Signals = "SIGINT") {
		if (!child?.pid) return false;
		try {
			process.kill(-child.pid, signal); // The whole group: Python and any docker client.
		} catch {
			child.kill(signal);
		}
		return true;
	}

	pi.on("session_shutdown", async () => {
		stop("SIGTERM");
	});

	pi.registerCommand("audit-config", {
		description: "AgentAudit demo settings (model, max-tasks, decomposition rounds, executors, ...)",
		handler: async (args, ctx) => {
			let settings = loadSettings();
			if (args.trim()) {
				settings = parseArgs(args, settings).settings;
				saveSettings(settings);
				ctx.ui.notify("AgentAudit settings saved", "info");
				return;
			}
			for (;;) {
				const rows = Object.entries(FLAGS).map(([flag, spec]) => `${flag.slice(2).padEnd(22)} ${String(settings[spec.key]) || (spec.key === "benchmarkDir" ? "(newest under runs/)" : "(default)")}   — ${spec.help}`);
				const choice = await ctx.ui.select("AgentAudit settings (Esc when done)", [...rows, "Reset all to defaults", "Save and close"]);
				if (!choice || choice === "Save and close") break;
				if (choice.startsWith("Reset")) {
					settings = { ...DEFAULTS };
					continue;
				}
				const flag = `--${choice.split(/\s+/)[0]}`;
				const spec = FLAGS[flag];
				try {
					let value: string | undefined;
					if (spec.type === "boolean") value = (await ctx.ui.select(flag, ["true", "false"])) ?? undefined;
					else if (spec.choices) value = (await ctx.ui.select(flag, spec.choices)) ?? undefined;
					else value = (await ctx.ui.input(`${flag} (${spec.help})`, String(settings[spec.key]))) ?? undefined;
					if (value === undefined) continue;
					if ((spec.key === "baseUrl" || spec.key === "benchmarkDir") && value === "") (settings as any)[spec.key] = "";
					else (settings as any)[spec.key] = coerce(flag, value);
				} catch (error) {
					ctx.ui.notify((error as Error).message, "error");
				}
			}
			saveSettings(settings);
			ctx.ui.notify(`AgentAudit settings saved to ${relative(ROOT, SETTINGS_FILE)}`, "info");
		},
	});

	pi.registerCommand("audit-stop", {
		description: "Stop the running AgentAudit run (it still writes its outputs)",
		handler: async (_args, ctx) => {
			if (!stop("SIGINT")) return ctx.ui.notify("No AgentAudit run is in progress", "info");
			ctx.ui.notify("Stopping: the running call finishes or is cut off, then outputs are written", "warning");
			const pid = child?.pid;
			setTimeout(() => child?.pid === pid && stop("SIGTERM"), 20000);
			setTimeout(() => child?.pid === pid && stop("SIGKILL"), 40000);
		},
	});

	pi.registerCommand("audit-open", {
		description: "Where the last AgentAudit run wrote its report and spreadsheets",
		handler: async (_args, ctx) => {
			if (!lastOut) return ctx.ui.notify("No AgentAudit run yet in this session", "info");
			ctx.ui.notify(`${join(lastOut, "analysis.md")}\n${join(lastOut, "analysis.json")}\n${join(lastOut, "spreadsheets")}/`, "info");
		},
	});

	pi.registerCommand("audit-clear", {
		description: "Remove the AgentAudit dashboard",
		handler: async (_args, ctx) => {
			if (child) return ctx.ui.notify("A run is in progress; /audit-stop first", "warning");
			ctx.ui.setWidget("agentaudit", undefined);
		},
	});

	pi.registerCommand("audit", {
		description: "Run AgentAudit live: Decomposer, generated tools, tests, Executors, verdict. Flags override /audit-config.",
		handler: async (args, ctx) => {
			if (!ctx.hasUI) return console.error("/audit needs the TUI (or RPC) to ask for the input and question");
			if (child) return ctx.ui.notify("An AgentAudit run is already in progress (/audit-stop to stop it)", "warning");
			let settings: Settings, extra: string[], script: Script;
			try {
				({ settings, extra, script } = parseArgs(args, loadSettings()));
			} catch (error) {
				return ctx.ui.notify((error as Error).message, "error");
			}

			let input: Input | undefined;
			try {
				if (script.chat) {
					input = await importChat(script.yes ? undefined : ctx, settings, resolve(ROOT, script.chat.replace(/^~(?=\/|$)/, homedir())),
						script.chatConversation);
				} else if (script.logs) {
					const logs = script.logs.map((log) => resolve(ROOT, log));
					const missing = logs.find((log) => !existsSync(log));
					if (missing) throw new Error(`No such file: ${missing}`);
					input = {
						label: logs.map((log) => (log.startsWith(ROOT) ? relative(ROOT, log) : log)).join(", "),
						args: [...logs.flatMap((log) => ["--logs", log]), ...(script.windows ? ["--windows", resolve(ROOT, script.windows)] : []),
							...(script.episodes ? ["--episodes"] : [])],
						logs,
					};
				} else input = await chooseInput(ctx, settings, lastInput);
			} catch (error) {
				return ctx.ui.notify((error as Error).message, "error");
			}
			if (!input) return;
			const typed = script.question ?? await ctx.ui.editor(
				input.hint ? `Question for the Executors — the benchmark asks: “${input.hint}”`
					: input.suggestion ? `Question for the Executors (yes/no), for example: “${input.suggestion}”`
					: "Question for the Executors (yes/no about each subject)",
				"",
			);
			const question = typed?.trim();
			if (!question) return ctx.ui.notify("No question given; nothing was run", "info");
			lastInput = input;

			const problems = (await Promise.all([checkModel(settings), checkDocker(pi, settings)])).filter(Boolean);
			if (problems.length) return ctx.ui.notify(problems.join("\n"), "error");

			const stamp = new Date().toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15);
			const out = join(ROOT, "runs", `pi-demo-${stamp}`);
			const argv = analyzeArgs(settings, input, question, out, extra);

			// The CLI's own estimate, sending nothing to the model.
			const preflight = await pi.exec(settings.python, ["-m", "agent_audit", ...argv, "--preflight"], { cwd: ROOT, timeout: 120000 });
			let estimate = "";
			try {
				const p = JSON.parse(preflight.stdout.slice(preflight.stdout.indexOf("{")));
				estimate = `${p.subjects} subject(s) · ${p.event_count} records · activity types: ${p.activity_types.join(", ")}\n`
					+ `first Decomposer request fits: ${p.first_request?.fits ? "yes" : `NO (${p.first_request?.reason})`}\n`
					+ `at least ${p.minimum_calls} model calls (budget ${p.max_calls})`;
			} catch {
				return ctx.ui.notify(`Preflight failed:\n${(preflight.stderr || preflight.stdout).slice(-800)}`, "error");
			}
			const title = `${settings.model} · ${settings.backend} · ${settings.toolMode} tools${settings.toolMode === "python" ? ` in ${settings.toolSandbox}` : ""} · max-tasks ${settings.maxTasks} · ${settings.decompositionRounds} decomposition round(s) · ${settings.executors} Executor(s)`;
			if (script.yes) ctx.ui.notify(`Starting (--yes): ${title}\n${estimate}`, "info");
			else if (!(await ctx.ui.confirm("Start the audit?", `${title}\n\n${estimate}`))) return;

			// What /audit-ask needs to put another question to this run later.
			mkdirSync(out, { recursive: true });
			writeFileSync(join(out, META), JSON.stringify({ input, question, title, created: new Date().toISOString() }, null, 2));
			launch(ctx, {
				argv, title, input, question, out, settings,
				then: (code) => {
					if (code !== 0 || !script.thenAsk.length) return;
					const [next, ...rest] = script.thenAsk;
					askFlow(ctx, settings, extra, { thenAsk: rest, question: next, yes: true, run: basename(out) });
				},
			});
		},
	});

	pi.registerCommand("audit-ask", {
		description: "Ask a new question of an earlier /audit run: its sub-tasks and tool results are reused, only the Executors run",
		handler: async (args, ctx) => {
			if (!ctx.hasUI) return console.error("/audit-ask needs the TUI (or RPC) to ask for the run and question");
			if (child) return ctx.ui.notify("An AgentAudit run is already in progress (/audit-stop to stop it)", "warning");
			let settings: Settings, extra: string[], script: Script;
			try {
				({ settings, extra, script } = parseArgs(args, loadSettings()));
			} catch (error) {
				return ctx.ui.notify((error as Error).message, "error");
			}
			await askFlow(ctx, settings, extra, script);
		},
	});

	/** /audit-ask, also run by /audit --then-ask once the run has finished. */
	async function askFlow(ctx: any, settings: Settings, extra: string[], script: Script) {
			const runs = demoRuns();
			if (!runs.length) return ctx.ui.notify("No finished /audit run with results yet; run /audit first", "info");
			let picked = script.run === "latest" ? runs[0] : runs.find((r) => r.name === script.run);
			if (script.run && !picked) return ctx.ui.notify(`No finished /audit run named ${script.run}`, "error");
			if (!picked) {
				const rows = runs.map((r) => `${r.name} · ${r.meta.input.label} · asked “${r.meta.question}”`);
				const pickedRow = await ctx.ui.select("Which run's results should the Executors read?", rows);
				if (!pickedRow) return;
				picked = runs[rows.indexOf(pickedRow)];
			}
			let analysis: any;
			try {
				analysis = JSON.parse(readFileSync(join(picked.dir, "analysis.json"), "utf8"));
			} catch (error) {
				return ctx.ui.notify(`Cannot read ${picked.name}/analysis.json: ${(error as Error).message}`, "error");
			}
			if (analysis.preparation_error || !(analysis.results ?? []).length) {
				return ctx.ui.notify(`${picked.name} has no measurements to ask about (${analysis.preparation_error ?? "no subjects"})`, "error");
			}
			const input: Input = picked.meta.input;
			const tools = (analysis.tools ?? []).length;
			const typed = script.question ?? await ctx.ui.editor(
				`New question for the Executors — reusing ${analysis.tasks.length} sub-tasks and ${tools} tools from ${picked.name}. It was asked: “${picked.meta.question}”${input.hint ? ` · the benchmark asks: “${input.hint}”` : ""}`,
				"",
			);
			const question = typed?.trim();
			if (!question) return ctx.ui.notify("No question given; nothing was run", "info");
			const problem = await checkModel(settings);
			if (problem) return ctx.ui.notify(problem, "error");

			const stamp = new Date().toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15);
			const out = join(picked.dir, "asks", stamp);
			const argv = [
				"ask", "--analysis", picked.dir, ...input.logs.flatMap((log) => ["--logs", log]),
				"--output", out, "--executor-mode", question,
				"--backend", settings.backend, "--model", settings.model,
				...(settings.baseUrl ? ["--base-url", settings.baseUrl] : []),
				"--executors", String(settings.executors), "--debate-rounds", String(settings.debateRounds),
				"--context", String(settings.context), "--max-calls", String(settings.maxCalls), "--timeout", String(settings.timeout),
				"--temperature", String(settings.temperature),
				...(input.context ? ["--executor-context", input.context] : []),
				...extra,
			];
			const subjects = analysis.results.length;
			const title = `${settings.model} · ${settings.backend} · ask · ${settings.executors} Executor(s) · reusing ${picked.name}`;
			const calls = settings.executors === 1 ? subjects : subjects * 3;
			const detail = `${title}\n\nReuses ${analysis.tasks.length} sub-tasks, ${tools} tools and their results on ${subjects} subject(s): no decomposition, tool building or tool runs.\nAt least ${calls} model calls, more if Executors A and B disagree and debate.`;
			if (script.yes) ctx.ui.notify(`Asking (--yes): ${detail}`, "info");
			else if (!(await ctx.ui.confirm("Ask the Executors?", detail))) return;
			launch(ctx, {
				argv, title, input, question, out, settings,
				reused: { from: picked.name, tasks: analysis.tasks, tools: analysis.tools ?? [], failures: analysis.tool_failures ?? [], results: analysis.results },
				then: (code) => {
					if (code !== 0 || !script.thenAsk.length) return;
					const [next, ...rest] = script.thenAsk;
					askFlow(ctx, settings, extra, { thenAsk: rest, question: next, yes: true, run: picked!.name });
				},
			});
	}

	interface LaunchOptions {
		argv: string[]; title: string; input: Input; question: string; out: string; settings: Settings;
		reused?: { from: string; tasks: any[]; tools: any[]; failures: any[]; results: any[] };
		then?: (code: number | undefined) => void; // after the run's end card
	}

	/** Start the bridge and draw what it reports. */
	function launch(ctx: any, { argv, title, input, question, out, settings, reused, then }: LaunchOptions) {
		lastOut = out;
		const built = new Set((reused?.tools ?? []).map((tool: any) => tool.task_id));
		view = {
			title, input: input.label, question, stage: reused ? "executors" : "decompose", started: Date.now(), calls: 0,
			maxCalls: settings.maxCalls, active: new Map(), log: [], outDir: relative(ROOT, out),
			tasks: (reused?.tasks ?? []).map((t: any) => ({
				id: t.id, description: t.description, status: built.has(t.id) ? "reused" : "failed",
				attempts: 0, tests: 0, testsFailed: 0, runs: 0,
			})),
			subjects: (reused?.results ?? []).map((r: any) => ({ id: r.subject, status: r.status, attention: (r.attention ?? []).length })),
		};
		const run = view;
		const toolTask = new Map<string, string>();
		const pendingTests = new Map<string, any[]>();
		const attempts = new Map<string, number>();
		let decomposePass = 0;
		let toolsAccepted = 0, failures = 0;
		const stderrTail: string[] = [];
		const task = (id?: string): TaskRow | undefined => (id ? run.tasks.find((t) => t.id === id) : undefined);

		ctx.ui.setWidget("agentaudit", (tui: any, theme: any) => {
			requestRender = () => tui.requestRender();
			return dashboard(run, theme);
		});
		ticker = setInterval(() => requestRender(), 120);
		post({ kind: "start", title, input: input.label, question, context: input.context ? readFileSync(input.context, "utf8") : undefined,
			reused: reused?.from, command: `python3 pi/agentaudit_bridge.py ${argv.map((a) => (/\s/.test(a) ? JSON.stringify(a) : a)).join(" ")}` });
		if (reused) {
			post({
				kind: "reuse", from: reused.from, tasks: reused.tasks.map((t: any) => ({ id: t.id, description: t.description, built: built.has(t.id) })),
				subjects: reused.results.map((r: any) => ({ subject: r.subject, status: r.status,
					checks: (r.checks ?? []).map((c: any) => ({ task_id: c.task_id, status: c.status, attention: c.attention, finding: c.finding })) })),
			});
		}

		const proc = spawn(settings.python, [BRIDGE, "--events-fd", "3", ...argv], {
			cwd: ROOT, detached: true, stdio: ["ignore", "pipe", "pipe", "pipe"],
			env: { ...process.env, PYTHONUNBUFFERED: "1" },
		});
		child = proc;
		proc.stdout?.resume();
		createInterface({ input: proc.stderr! }).on("line", (line) => {
			stderrTail.push(line);
			if (stderrTail.length > 40) stderrTail.shift();
		});

		const handle = (ev: any) => {
			switch (ev.type) {
				case "model_call":
					run.calls = ev.n;
					break;
				case "log":
					run.log.push(String(ev.message).replace(/^\[[^\]]*\]\s*/, ""));
					if (run.log.length > 50) run.log.shift();
					break;
				case "llm_start": {
					run.active.set(ev.id, { ...ev, started: Date.now() });
					const taskId = ev.task_id ?? toolTask.get(ev.tool);
					const row = task(taskId);
					if (ev.role === "build_tool") {
						run.stage = "build";
						attempts.set(taskId, (attempts.get(taskId) ?? 0) + 1);
						if (row) Object.assign(row, { status: ev.repair ? "rebuilding" : "building", attempts: attempts.get(taskId), tests: 0, testsFailed: 0, review: undefined });
					} else if (ev.role === "test_invocation" && row) row.status = "testing";
					else if (ev.role === "test_review" && row) row.status = "reviewing";
					else if (/^(executor|debate|synthesize)/.test(ev.role)) run.stage = "executors";
					break;
				}
				case "llm_end": {
					run.active.delete(ev.id);
					if (!ev.ok) break;
					const r = ev.result;
					if (ev.role === "decompose" || ev.role === "decompose_refine") {
						decomposePass++;
						const old = new Map(run.tasks.map((t) => [t.id, t]));
						run.tasks = (r.tasks ?? []).map((t: any) => old.get(t.id) ?? { id: t.id, description: t.description, status: "queued", attempts: 0, tests: 0, testsFailed: 0, runs: 0 });
						post({ kind: "decompose", role: ev.role, pass: decomposePass, tasks: r.tasks ?? [], dropped: r.dropped ?? [], seconds: ev.seconds });
					} else if (ev.role === "build_tool" && r) {
						toolTask.set(r.name, r.task_id);
						const row = task(r.task_id);
						if (row) row.tool = r.name;
						pendingTests.set(r.task_id, []);
						post({ kind: "tool_source", name: r.name, task_id: r.task_id, toolKind: r.kind, description: r.description,
							source: r.source ?? JSON.stringify(r.query ?? r, null, 2), attempt: attempts.get(r.task_id) ?? 1,
							repair_feedback: ev.repair_feedback, seconds: ev.seconds });
					} else if (/^(executor|debate|synthesize)/.test(ev.role)) {
						post({ kind: "executor", role: ev.role, subject: ev.subject, result: r, seconds: ev.seconds });
					}
					break;
				}
				case "tool_test": {
					const row = task(ev.task_id);
					if (row) {
						row.tests += 1;
						if (!ev.ok) row.testsFailed += 1;
					}
					pendingTests.get(ev.task_id)?.push(ev);
					break;
				}
				case "tool_review": {
					const row = task(ev.task_id);
					if (row) row.review = ev.accurate;
					post({ kind: "tool_tests", task_id: ev.task_id, tool: ev.tool, tests: pendingTests.get(ev.task_id) ?? [], review: ev });
					pendingTests.set(ev.task_id, []);
					break;
				}
				case "tool_rejected": {
					const row = task(ev.task_id);
					if (row) row.status = "rejected";
					const tests = pendingTests.get(ev.task_id);
					if (tests?.length) post({ kind: "tool_tests", task_id: ev.task_id, tool: row?.tool, tests });
					pendingTests.set(ev.task_id, []);
					post({ kind: "tool_verdict", status: "rejected", task_id: ev.task_id, reason: ev.reason });
					break;
				}
				case "tool_failed": {
					failures++;
					const row = task(ev.task_id);
					if (row) row.status = "failed";
					post({ kind: "tool_verdict", status: "failed", task_id: ev.task_id, attempts: ev.attempts, reason: ev.error });
					break;
				}
				case "tool_accepted": {
					toolsAccepted++;
					const row = task(ev.task_id);
					if (row) Object.assign(row, { status: "accepted", tool: ev.tool?.name });
					const tests = pendingTests.get(ev.task_id);
					if (tests?.length) post({ kind: "tool_tests", task_id: ev.task_id, tool: ev.tool?.name, tests });
					pendingTests.set(ev.task_id, []);
					post({ kind: "tool_verdict", status: "accepted", task_id: ev.task_id, tool: ev.tool?.name });
					break;
				}
				case "sandbox_run":
					run.lastSandbox = `${ev.ok ? "✓" : "✗"} ${ev.tool} on ${ev.records} record(s) in ${ev.sandbox.replace("PythonRunner", "").toLowerCase()} · ${ev.seconds}s${ev.ok ? ` → ${String(ev.summary?.text ?? "").slice(0, 120)}` : ` → ${ev.error}`}`;
					break;
				case "tool_exec":
					if (ev.phase === "subject_analysis") {
						const row = task(ev.task_id);
						if (row) row.runs += 1;
					}
					break;
				case "subject_start":
					run.stage = "measure";
					if (!run.subjects.find((s) => s.id === ev.subject)) run.subjects.push({ id: ev.subject, status: "running" });
					break;
				case "subject_done": {
					const s = run.subjects.find((x) => x.id === ev.subject);
					if (s) Object.assign(s, { status: ev.status, attention: ev.attention?.length ?? 0 });
					post({ ...ev, kind: "subject" });
					break;
				}
				case "question_start":
					run.stage = "executors";
					break;
				case "answer": {
					run.stage = "verdict";
					const s = run.subjects.find((x) => x.id === ev.subject);
					if (s) s.answer = ev.answer;
					const label = input!.hint && question === input!.hint ? input!.label_for?.[ev.subject] : undefined;
					post({ kind: "verdict", answer: ev, label });
					break;
				}
				case "run_end":
					run.code = ev.code;
					break;
			}
			requestRender();
		};

		createInterface({ input: proc.stdio[3] as any }).on("line", (line) => {
			try {
				handle(JSON.parse(line));
			} catch (error) {
				run.log.push(`bad event: ${(error as Error).message}`);
			}
		});

		proc.on("close", (code) => {
			child = undefined;
			if (ticker) clearInterval(ticker);
			run.ended = Date.now();
			run.active.clear();
			run.code = run.code ?? code ?? undefined;
			run.stage = run.code === 0 ? "done" : "failed";
			const report = existsSync(join(out, "analysis.md")) ? relative(ROOT, join(out, "analysis.md")) : undefined;
			post({
				kind: "end", code: run.code, seconds: (run.ended - run.started) / 1000, calls: run.calls,
				tools: reused ? reused.tools.length : toolsAccepted, failures: reused ? reused.failures.length : failures, report, reused: !!reused,
				stderr: stderrTail.slice(-15).join("\n"),
				error: run.code === 0 ? undefined : stderrTail.filter((l) => /agent-audit:|Error|error/.test(l)).slice(-3).join("\n") || undefined,
			});
			then?.(run.code);
			requestRender();
		});
	}
}
