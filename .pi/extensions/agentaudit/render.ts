/**
 * AgentAudit live view: the dashboard widget and the transcript cards.
 *
 * The widget is redrawn on every bridge event and spinner tick. Cards are
 * custom session entries (pi.appendEntry): they stay in the transcript, expand
 * with Pi's expand key, and are never sent to Pi's own model.
 */
import { highlightCode } from "@earendil-works/pi-coding-agent";
import { Box, Text, truncateToWidth } from "@earendil-works/pi-tui";

export const CARD = "agentaudit-card";
const SPIN = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
export const STAGES = ["decompose", "build", "measure", "executors", "verdict"] as const;
export type Stage = (typeof STAGES)[number] | "idle" | "done" | "failed";
const STAGE_LABEL: Record<string, string> = {
	decompose: "Decompose", build: "Build & test tools", measure: "Run tools", executors: "Executors", verdict: "Verdict",
};

export interface TaskRow {
	id: string;
	description?: string;
	status: string; // queued | building | rebuilding | testing | reviewing | accepted | rejected | failed
	attempts: number;
	tests: number;
	testsFailed: number;
	review?: boolean;
	tool?: string;
	runs: number;
}

export interface ActiveCall { id: number; role: string; subject?: string; task_id?: string; tool?: string; invocation?: number; repair?: boolean; started: number }

export interface RunView {
	title: string; // model · mode · sandbox
	input: string;
	question: string;
	stage: Stage;
	started: number;
	ended?: number;
	calls: number;
	maxCalls?: number;
	active: Map<number, ActiveCall>;
	tasks: TaskRow[];
	subjects: { id: string; status: string; attention?: number; answer?: string }[];
	lastSandbox?: string;
	log: string[];
	code?: number;
	outDir: string;
}

export function clock(seconds: number): string {
	const s = Math.max(0, Math.floor(seconds));
	const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
	return h ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}` : `${m}:${String(r).padStart(2, "0")}`;
}

const ROLE_LABEL: Record<string, string> = {
	decompose: "Decomposer", decompose_refine: "Decomposer (refine)", build_tool: "Tool Builder",
	test_invocation: "Tester", test_review: "Reviewer", executor_a: "Executor A", executor_b: "Executor B",
	debate_a: "Executor A (debate)", debate_b: "Executor B (debate)", synthesize_a: "Executor A (synthesis)",
};
export const roleLabel = (role: string) => ROLE_LABEL[role] ?? role;

function statusMark(theme: any, row: TaskRow, frame: string): string {
	switch (row.status) {
		case "accepted":
		case "reused": return theme.fg("success", "✓");
		case "failed": return theme.fg("error", "✗");
		case "rejected": return theme.fg("warning", "↻");
		case "queued": return theme.fg("dim", "·");
		default: return theme.fg("accent", frame);
	}
}

function statusText(row: TaskRow): string {
	switch (row.status) {
		case "building": return "Tool Builder writing the tool";
		case "rebuilding": return `rebuilding after rejection (attempt ${row.attempts})`;
		case "testing": return `invocation tests ${row.tests}/3`;
		case "reviewing": return "accuracy review";
		case "accepted": return `accepted${row.review ? " · 3/3 tests · review ✓" : ""}${row.runs ? ` · ran ${row.runs}×` : ""}`;
		case "rejected": return "rejected, waiting for rebuild";
		case "failed": return "no tool: check not performed";
		case "reused": return "reused: tool and its results from the earlier run";
		default: return "queued";
	}
}

/** The dashboard above the editor. */
export function dashboard(view: RunView, theme: any) {
	return {
		invalidate() {},
		render(width: number): string[] {
			const now = view.ended ?? Date.now();
			const frame = SPIN[Math.floor(Date.now() / 100) % SPIN.length];
			const lines: string[] = [];
			const done = view.stage === "done" || view.stage === "failed";
			const head = `${theme.bold(theme.fg("accent", "AgentAudit"))} ${theme.fg("muted", view.title)}`;
			const meter = `${clock((now - view.started) / 1000)} · ${view.calls}${view.maxCalls ? `/${view.maxCalls}` : ""} model calls`;
			lines.push(`${head}  ${theme.fg("dim", meter)}`);
			lines.push(theme.fg("dim", `input ${view.input}`));
			lines.push(theme.fg("dim", `question “${view.question}”`));

			const current = STAGES.indexOf(view.stage as any);
			const built = view.tasks.filter((t) => ["accepted", "failed", "reused"].includes(t.status)).length;
			const bar = STAGES.map((stage, index) => {
				let label = STAGE_LABEL[stage];
				if (stage === "build" && view.tasks.length) label += ` ${built}/${view.tasks.length}`;
				if (stage === "measure" && view.subjects.length) {
					label += ` ${view.subjects.filter((s) => s.status !== "running").length}/${view.subjects.length}`;
				}
				if (done || index < current) return theme.fg(view.stage === "failed" && index >= current ? "dim" : "success", `● ${label}`);
				if (index === current) return theme.bold(theme.fg("accent", `${frame} ${label}`));
				return theme.fg("dim", `○ ${label}`);
			});
			lines.push(bar.join(theme.fg("dim", " ─ ")));

			for (const call of view.active.values()) {
				const about = [call.task_id ?? call.tool, call.invocation ? `invocation ${call.invocation}` : "", call.subject]
					.filter(Boolean).join(" · ");
				lines.push(`${theme.fg("accent", frame)} ${theme.bold(roleLabel(call.role))}${call.repair ? theme.fg("warning", " (repair)") : ""} ${theme.fg("muted", about)} ${theme.fg("dim", clock((Date.now() - call.started) / 1000))}`);
			}
			if (view.lastSandbox) lines.push(theme.fg("dim", `sandbox ${view.lastSandbox}`));

			if (view.tasks.length) {
				lines.push(theme.fg("toolTitle", `Sub-agents from the Decomposer (${view.tasks.length})`));
				const order = (t: TaskRow) =>
					["building", "rebuilding", "testing", "reviewing"].includes(t.status) ? 0 : t.status === "rejected" ? 1 : t.status === "queued" ? 3 : 2;
				const shown = [...view.tasks].sort((a, b) => order(a) - order(b)).slice(0, 10);
				const idWidth = Math.min(34, Math.max(...shown.map((t) => t.id.length)) + 2);
				for (const row of view.tasks.filter((t) => shown.includes(t))) {
					lines.push(` ${statusMark(theme, row, frame)} ${row.id.padEnd(idWidth)}${theme.fg("muted", statusText(row))}`);
				}
				if (view.tasks.length > shown.length) lines.push(theme.fg("dim", `   … ${view.tasks.length - shown.length} more`));
			}
			if (view.subjects.some((s) => s.answer)) {
				lines.push(view.subjects.filter((s) => s.answer)
					.map((s) => `${s.id}: ${answerText(theme, s.answer!)}`).join("   "));
			}
			if (!done && view.log.length) lines.push(theme.fg("dim", `› ${view.log[view.log.length - 1]}`));
			if (done) {
				const status = view.stage === "done" ? theme.fg("success", "finished") : theme.fg("error", `stopped (exit ${view.code})`);
				lines.push(`${status} ${theme.fg("dim", `· outputs in ${view.outDir} · /audit-open · /audit-clear`)}`);
			}
			return lines.map((line) => truncateToWidth(line, width));
		},
	};
}

export function answerText(theme: any, answer: string): string {
	const color = answer === "yes" ? "warning" : answer === "no" ? "success" : "muted";
	return theme.bold(theme.fg(color, answer.toUpperCase()));
}

function json(value: unknown, limit = 1200): string {
	const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
	return text.length > limit ? `${text.slice(0, limit)}… (${text.length - limit} more chars)` : text;
}

function card(theme: any, title: string, body: string[]): Box {
	const box = new Box(1, 0, (text: string) => theme.bg("customMessageBg", text));
	box.addChild(new Text(title, 0, 0));
	if (body.length) box.addChild(new Text(body.join("\n"), 0, 0));
	return box;
}

const label = (theme: any, text: string) => theme.fg("toolTitle", theme.bold(text));
const dim = (theme: any, text: string) => theme.fg("dim", text);
const more = (theme: any, expanded: boolean) => (expanded ? [] : [dim(theme, "  (expand for details)")]);

/** One card per milestone, drawn from the entry's data. */
export function renderCard(entry: any, { expanded }: { expanded: boolean }, theme: any) {
	const d = entry.data ?? {};
	switch (d.kind) {
		case "start":
			return card(theme, `${theme.bold(theme.fg("accent", d.reused ? `▶ AgentAudit question, reusing ${d.reused}` : "▶ AgentAudit run"))} ${theme.fg("muted", d.title)}`, [
				`${dim(theme, "input")}    ${d.input}`,
				`${dim(theme, "question")} ${theme.italic(d.question)}`,
				...(d.context ? [`${dim(theme, "context")}  ${expanded ? d.context : json(d.context, 160)}`] : []),
				...(expanded ? [dim(theme, d.command)] : []),
			]);
		case "reuse": {
			const body = (d.tasks as any[]).map((t) => ` ${t.built ? theme.fg("success", "✓") : theme.fg("error", "✗")} ${theme.fg("accent", t.id)} ${dim(theme, t.built ? t.description ?? "" : "no tool: check not performed")}`);
			if (expanded) {
				for (const subject of d.subjects as any[]) {
					body.push(theme.fg("toolTitle", `  ${subject.subject} (${subject.status})`));
					for (const check of subject.checks) {
						const flag = check.attention === true ? theme.fg("warning", "⚑") : dim(theme, "·");
						body.push(`   ${flag} ${theme.fg("accent", check.task_id)} ${dim(theme, json(check.finding ?? check.status, 200))}`);
					}
				}
			} else body.push(...more(theme, expanded));
			const tools = (d.tasks as any[]).filter((t) => t.built).length;
			return card(theme, `${label(theme, `♻ Reusing ${d.from}`)} ${dim(theme, `${d.tasks.length} sub-tasks · ${tools} tools · ${d.subjects.length} subject(s) measured · no decomposition, tool building or tool runs`)}`, body);
		}
		case "decompose": {
			const body = (d.tasks as any[]).map((task, i) =>
				expanded
					? `${theme.fg("accent", `${i + 1}. ${task.id}`)}\n   ${task.description}\n   ${dim(theme, `expects: ${task.expected_result}`)}\n   ${dim(theme, `reads: ${(task.activity_types ?? []).join(", ")}`)}`
					: ` ${theme.fg("accent", `${String(i + 1).padStart(2)}. ${task.id}`)} ${dim(theme, task.description ?? "")}`);
			if (d.dropped?.length) body.push(theme.fg("warning", `dropped as still defective: ${d.dropped.map((t: any) => t.id).join(", ")}`));
			return card(theme, `${label(theme, `◆ ${d.role === "decompose" ? "Decomposer" : "Decomposer refinement"}`)} ${dim(theme, `pass ${d.pass} · ${d.tasks.length} sub-tasks · ${d.seconds}s`)}`, body);
		}
		case "tool_source": {
			let code: string[];
			try {
				code = d.toolKind === "python" ? (highlightCode(d.source ?? "", "python") as string[]) : String(d.source ?? "").split("\n");
			} catch {
				code = String(d.source ?? "").split("\n"); // No theme loaded (outside the TUI).
			}
			const shown = expanded ? code : code.slice(0, 14);
			return card(theme, `${label(theme, `⚙ Tool Builder → ${d.name}`)} ${dim(theme, `for ${d.task_id} · ${d.toolKind} tool · ${d.attempt > 1 ? `attempt ${d.attempt} · ` : ""}${d.seconds}s`)}`, [
				theme.fg("muted", d.description ?? ""),
				...(d.repair_feedback && expanded ? [theme.fg("warning", `repair feedback: ${d.repair_feedback}`)] : []),
				...shown,
				...(code.length > shown.length ? [dim(theme, `  … ${code.length - shown.length} more lines (expand)`)] : []),
			]);
		}
		case "tool_tests": {
			const body: string[] = [];
			for (const test of d.tests as any[]) {
				const mark = test.ok ? theme.fg("success", "✓") : theme.fg("error", "✗");
				const observed = test.observed?.summary?.text ?? test.error ?? "";
				body.push(` ${mark} invocation ${test.invocation} on ${test.subject} ${dim(theme, `(${test.inputs?.records ?? "?"} records)`)}`);
				if (expanded) {
					const params = Object.fromEntries(Object.entries(test.params ?? {}).filter(([k]) => !["subject", "records_extent", "reference_extent", "extent_unit"].includes(k)));
					if (Object.keys(params).length) body.push(dim(theme, `     params   ${JSON.stringify(params)}`));
					if (test.expected) body.push(dim(theme, `     expected ${test.expected}`));
				}
				body.push(`     ${theme.fg("muted", "observed")} ${expanded ? json(test.observed ?? test.error, 1500) : json(observed, 160)}`);
			}
			if (d.review !== undefined) {
				body.push(d.review.accurate
					? ` ${theme.fg("success", "✓")} Reviewer: accurate`
					: ` ${theme.fg("error", "✗")} Reviewer: inaccurate\n     ${theme.fg("warning", d.review.errors.join("\n     "))}`);
			}
			return card(theme, `${label(theme, `🧪 Unit tests → ${d.tool}`)} ${dim(theme, `for ${d.task_id}`)}`, body);
		}
		case "tool_verdict": {
			const ok = d.status === "accepted";
			const head = ok ? theme.fg("success", `✓ Tool accepted: ${d.tool}`) : d.status === "failed"
				? theme.fg("error", `✗ No tool for ${d.task_id} after ${d.attempts} attempts — check recorded as not performed`)
				: theme.fg("warning", `↻ Tool rejected for ${d.task_id} — back to the Tool Builder`);
			return card(theme, theme.bold(head), d.reason ? [theme.fg("muted", expanded ? d.reason : json(d.reason, 300))] : []);
		}
		case "subject": {
			const body = (d.checks as any[]).map((check) => {
				const flag = check.attention === true ? theme.fg("warning", "⚑") : check.status === "computed" ? theme.fg("success", "·") : theme.fg("dim", "–");
				const finding = check.finding ?? check.status;
				return ` ${flag} ${theme.fg("accent", check.task_id)} ${expanded ? `\n     ${finding}${check.metrics ? `\n     ${dim(theme, json(check.metrics, 600))}` : ""}` : dim(theme, json(finding, 140))}`;
			});
			if (d.error) body.push(theme.fg("error", d.error));
			const flagged = (d.attention ?? []).length;
			return card(theme, `${label(theme, `▦ Tools ran on ${d.subject}`)} ${dim(theme, `${d.checks.length} checks · ${flagged} need attention · ${Math.round(d.seconds ?? 0)}s`)}`, body);
		}
		case "executor": {
			const r = d.result ?? {};
			const body = [`${answerText(theme, r.answer ?? "?")}  ${r.rationale ?? ""}`];
			if (expanded) {
				if (r.observed_behavior) body.push(`${dim(theme, "observed")}  ${r.observed_behavior}`);
				if (r.basis_of_judgment) body.push(`${dim(theme, "basis")}     ${r.basis_of_judgment}`);
				for (const sub of r.subtasks ?? []) {
					const color = sub.bearing === "supports" ? "warning" : sub.bearing === "contradicts" ? "success" : "dim";
					body.push(`  ${theme.fg(color, (sub.bearing ?? "").padEnd(11))} ${theme.fg("accent", sub.task_id)} ${dim(theme, sub.result ?? "")}`);
				}
			} else body.push(...more(theme, expanded));
			return card(theme, `${label(theme, `⚖ ${roleLabel(d.role)}`)} ${dim(theme, `${d.subject ?? ""} · ${d.seconds}s`)}`, body);
		}
		case "verdict": {
			const a = d.answer ?? {};
			const body = [
				`${answerText(theme, a.answer ?? "?")}  ${a.rationale ?? ""}`,
				dim(theme, `consensus ${a.consensus === null ? "n/a (one Executor)" : a.consensus ? "yes" : "no"} · debate rounds ${a.debate_rounds ?? 0} · review required ${a.review_required ? "yes" : "no"}${a.status !== "complete" ? ` · ${a.status}: ${a.error_type ?? ""}` : ""}`),
			];
			if (d.label) body.push(theme.fg("muted", `benchmark label for this question: ${d.label.toUpperCase()} → ${d.label === a.answer ? theme.fg("success", "match") : theme.fg("error", "mismatch")}`));
			return card(theme, theme.bold(theme.fg("accent", `★ Verdict for ${a.subject}`)), body);
		}
		case "end":
			return card(theme, theme.bold(d.code === 0 ? theme.fg("success", "■ Run finished") : theme.fg("error", `■ Run ended (exit ${d.code})`)), [
				dim(theme, `${clock(d.seconds)} · ${d.calls} model calls · ${d.tools} tools${d.reused ? " (reused)" : ""} · ${d.failures} checks not performed`),
				...(d.error ? [theme.fg("error", d.error)] : []),
				`${dim(theme, "report")} ${d.report ?? "(none)"}`,
				...(expanded && d.stderr ? [dim(theme, d.stderr)] : []),
			]);
		case "note":
			return card(theme, theme.fg(d.level === "error" ? "error" : "warning", d.text), []);
		default:
			return new Text(dim(theme, `[agentaudit] ${json(d, 200)}`), 0, 0);
	}
}
