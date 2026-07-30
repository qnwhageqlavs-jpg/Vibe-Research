import { useState, useRef, useEffect, useMemo } from "react";
import { Link } from "react-router-dom";
import { Sparkles, X, Settings, Send, Loader2, Wrench, AlertCircle } from "lucide-react";
import { cn } from "@/lib/utils";
import { hasLlm, chatStream, type ChatMsg } from "@/lib/llm";
import { ApiError } from "@/lib/api";
import { SaveNoteButton } from "@/components/ui/SaveNoteButton";

interface Props {
  // 本分栏/本页要喂给用户 AI 的上下文，作为对话的系统上下文。
  context: string;
  suggestions?: string[];
  label?: string;
  // buyworthiness 模式：专做「值不值得买」分析（A 股）。打开面板自动跑、解析 verdict 徽章。
  mode?: string;
  code?: string;
}

const TOOL_LABEL: Record<string, string> = {
  query_quote: "查行情",
  query_valuation: "查估值",
  query_valuation_percentile: "查估值分位",
  query_fund_flow: "查资金流",
  query_margin: "查融资融券",
  query_holders: "查股东户数",
  query_financials: "查财报",
  query_dragon_tiger: "查龙虎榜",
  query_lockup: "查解禁",
  query_reports: "查研报",
  query_news: "查新闻",
  query_concepts: "查板块",
};

// 数据溯源：把工具调用的关键参数压成一小段（查了哪只/哪些代码）。
const argStr = (a: Record<string, unknown>): string => {
  if (Array.isArray(a.codes)) return (a.codes as unknown[]).join(",");
  if (typeof a.code === "string") return a.code;
  return "";
};

interface ToolUse { name: string; arg: string }

type Verdict = "值得关注" | "观望" | "回避";
const VERDICT_ORDER: Verdict[] = ["值得关注", "观望", "回避"];

// 从 AI 回答里解析综合 verdict（优先匹配固定格式【综合 verdict】…）。
function parseVerdict(text: string): Verdict | null {
  const m =
    text.match(/【综合\s*verdict】\s*(值得关注|观望|回避)/i) ||
    text.match(/(值得关注|观望|回避)/);
  if (!m) return null;
  const v = m[1] as Verdict;
  return VERDICT_ORDER.includes(v) ? v : null;
}

const VERDICT_CLS: Record<Verdict, string> = {
  值得关注: "bg-primary/20 text-primary border-primary/40",
  观望: "bg-muted/40 text-muted-foreground border-border",
  回避: "bg-destructive/15 text-destructive border-destructive/40",
};

// 「问 AI」入口 —— 把当前分栏内容作为上下文，调用户自己配置的模型；
// AI 可自行调 A股数据工具作答。结论由用户模型给出，本产品不校准、不负责。
export function AskAiButton({ context, suggestions = [], label = "问 AI", mode = "", code = "" }: Props) {
  const isBw = mode === "buyworthiness";
  const [open, setOpen] = useState(false);
  const [configured, setConfigured] = useState(false);
  const [msgs, setMsgs] = useState<(ChatMsg & { tools?: ToolUse[] })[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  // 在跑的流式请求：关面板/换问题时中止，省用户的订阅/API 额度，也防迟到 chunk 写进新气泡
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (open) setConfigured(hasLlm());
  }, [open]);

  useEffect(() => () => abortRef.current?.abort(), []); // 组件卸载兜底

  const close = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setLoading(false);
    setOpen(false);
  };

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [msgs, loading]);

  // 核心流式执行：history 为发给模型的消息；showUserBubble=true 时先渲染用户气泡。
  const runStream = async (history: ChatMsg[], showUserBubble: boolean, userText: string) => {
    if (loading) return;
    setErr(null);
    setMsgs((m) =>
      showUserBubble
        ? [...m, { role: "user", content: userText }, { role: "assistant", content: "", tools: [] }]
        : [...m, { role: "assistant", content: "", tools: [] }],
    );
    setLoading(true);
    // 更新「最后一条 assistant 气泡」（不可变）。
    const patchLast = (fn: (msg: ChatMsg & { tools?: ToolUse[] }) => ChatMsg & { tools?: ToolUse[] }) =>
      setMsgs((m) => m.map((msg, i) => (i === m.length - 1 && msg.role === "assistant" ? fn(msg) : msg)));
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;
    // 只有仍是「当前这次请求」才允许写 UI——旧请求的迟到 chunk 直接丢弃
    const alive = () => abortRef.current === ac && !ac.signal.aborted;
    try {
      await chatStream(
        history,
        context,
        {
          onTool: (tool, args) => { if (alive()) patchLast((msg) => ({ ...msg, tools: [...(msg.tools || []), { name: tool, arg: argStr(args) }] })); },
          onDelta: (t) => { if (alive()) patchLast((msg) => ({ ...msg, content: msg.content + t })); },
        },
        ac.signal,
        isBw ? { mode, code } : undefined,
      );
    } catch (e) {
      // 出错/中止：去掉尾部空 assistant 气泡；主动中止不算错误，不提示
      setMsgs((m) => m.filter((msg, i) => !(i === m.length - 1 && msg.role === "assistant" && !msg.content)));
      if (!ac.signal.aborted) setErr(e instanceof ApiError ? e.message : "对话失败");
    } finally {
      if (abortRef.current === ac) {
        abortRef.current = null;
        setLoading(false);
      }
    }
  };

  const send = async (text: string) => {
    const q = text.trim();
    if (!q || loading) return;
    setInput("");
    const history: ChatMsg[] = [...msgs.map(({ role, content }) => ({ role, content })), { role: "user", content: q }];
    await runStream(history, true, q);
  };

  // buyworthiness 模式：面板打开且已接入 AI 时，自动开跑（无需用户先打字）。
  useEffect(() => {
    if (open && isBw && configured && !loading && msgs.length === 0) {
      void runStream([], false, "");
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, configured, msgs.length, loading]);

  // 从最新一条 assistant 回答解析 verdict，buyworthiness 模式用于顶部徽章。
  const verdict = useMemo(() => {
    if (!isBw) return null;
    const last = [...msgs].reverse().find((m) => m.role === "assistant" && m.content);
    return last ? parseVerdict(last.content) : null;
  }, [msgs, isBw]);

  return (
    <>
      <button
        onClick={() => setOpen(true)}
        className={cn(
          "inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium shadow-glow transition-colors",
          isBw ? "bg-primary/25 text-primary hover:bg-primary/35" : "bg-primary/15 text-primary hover:bg-primary/25",
        )}
      >
        {isBw ? <span className="font-semibold">该不该买</span> : (<><Sparkles className="h-4 w-4" />{label}</>)}
      </button>

      {open && (
        <div className="fixed inset-0 z-50 flex justify-end">
          <div className="absolute inset-0 bg-black/50" onClick={close} />
          <aside className="glass relative m-3 flex w-full max-w-md flex-col rounded-2xl">
            <div className="flex items-center justify-between border-b border-border/60 p-4">
              <span className="flex items-center gap-2 font-semibold text-glow">
                {isBw ? (
                  <>
                    <span className="text-primary">该不该买</span>
                    {verdict && (
                      <span className={cn("rounded-full border px-2 py-0.5 text-[11px] font-semibold", VERDICT_CLS[verdict])}>
                        {verdict}
                      </span>
                    )}
                  </>
                ) : (
                  <>
                    <Sparkles className="h-4 w-4 text-primary" /> 问 AI · 本页上下文
                  </>
                )}
              </span>
              <button onClick={close} className="text-muted-foreground hover:text-foreground">
                <X className="h-4 w-4" />
              </button>
            </div>

            {!configured ? (
              // 未接入 AI：引导去设置
              <div className="flex-1 space-y-4 overflow-auto p-4 text-sm">
                <div className="rounded-lg border border-warning/30 bg-warning/5 p-3 text-xs text-muted-foreground">
                  分析结论由你自己配置的 AI 给出，本产品只负责把本页数据打包成上下文、并让 AI 能调数据工具，
                  <b className="text-foreground">不校准、不背书、不对结果负责</b>。
                </div>
                <div>
                  <p className="mb-1.5 text-xs font-medium text-muted-foreground">将随提问发给 AI 的本页上下文：</p>
                  <pre className="max-h-48 overflow-auto whitespace-pre-wrap rounded-lg bg-black/30 p-3 font-mono text-[11px] leading-relaxed text-muted-foreground">
{context}
                  </pre>
                </div>
                <Link to="/settings" className="flex items-center justify-center gap-2 rounded-lg bg-primary/15 px-3 py-2 text-sm font-medium text-primary hover:bg-primary/25">
                  <Settings className="h-4 w-4" /> 先接入你的 AI（订阅 / API）
                </Link>
              </div>
            ) : (
              // 已接入：真对话
              <>
                <div ref={scrollRef} className="flex-1 space-y-3 overflow-auto p-4 text-sm">
                  {msgs.length === 0 && (
                    <div className="rounded-lg border border-warning/30 bg-warning/5 p-3 text-xs text-muted-foreground">
                      {isBw ? (
                        <>基于五维框架（估值 / 资金面 / 财报质量 / 行业景气 / 事件催化与风险）取证后，给出 <b className="text-foreground">【综合 verdict】+ 置信度 + 关键风险</b>。这是个人研究辅助，<b className="text-foreground">不构成投资建议</b>。</>
                      ) : (
                        <>AI 可基于本页上下文、并自行调取 A股行情/估值/研报数据作答。结论由你的模型给出，<b className="text-foreground">不构成投资建议</b>。</>
                      )}
                    </div>
                  )}
                  {msgs.map((m, i) => (
                    <div key={i} className={cn("flex", m.role === "user" ? "justify-end" : "justify-start")}>
                      <div className={cn(
                        "max-w-[85%] rounded-2xl px-3 py-2 leading-relaxed",
                        m.role === "user" ? "bg-primary/20 text-foreground" : "bg-muted/40 text-foreground",
                      )}>
                        {m.tools && m.tools.length > 0 && (
                          <div className="mb-1.5 flex flex-wrap items-center gap-1">
                            <span className="text-[10px] text-muted-foreground/70">数据来源</span>
                            {m.tools.map((t, j) => (
                              <span key={j} className="inline-flex items-center gap-0.5 rounded-full bg-primary/10 px-2 py-0.5 text-[10px] text-primary">
                                <Wrench className="h-2.5 w-2.5" /> {TOOL_LABEL[t.name] || t.name}{t.arg ? ` ${t.arg}` : ""}
                              </span>
                            ))}
                          </div>
                        )}
                        <p className="whitespace-pre-wrap">{m.content}</p>
                        {m.role === "assistant" && m.content && !(loading && i === msgs.length - 1) && (
                          <div className="mt-1.5"><SaveNoteButton kind="问AI" title={`${isBw ? "该不该买 · " : ""}问 AI · ${msgs[i - 1]?.content?.slice(0, 24) || "对话"}`} content={m.content} /></div>
                        )}
                      </div>
                    </div>
                  ))}
                  {loading && (
                    <div className="flex items-center gap-2 text-xs text-muted-foreground">
                      <Loader2 className="h-3.5 w-3.5 animate-spin" /> {isBw ? "AI 正在取证五维并给 verdict…" : "AI 正在思考 / 调取数据…"}
                    </div>
                  )}
                  {err && (
                    <div className="flex items-center gap-2 rounded-lg border border-destructive/30 bg-destructive/5 p-2 text-xs text-destructive">
                      <AlertCircle className="h-3.5 w-3.5 shrink-0" /> {err}
                    </div>
                  )}
                  {msgs.length === 0 && !isBw && suggestions.length > 0 && (
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {suggestions.map((s) => (
                        <button key={s} onClick={() => send(s)} className="rounded-full border border-border bg-muted/40 px-2.5 py-1 text-xs hover:border-primary/40 hover:text-primary">
                          {s}
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <div className="border-t border-border/60 p-3">
                  <div className="flex items-end gap-2">
                    <textarea
                      value={input}
                      onChange={(e) => setInput(e.target.value)}
                      onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input); } }}
                      rows={1}
                      placeholder={isBw ? "想追问可以直接问（如：那现在是不是好买点？）" : "就本页内容提问…"}
                      className="flex-1 resize-none rounded-lg border border-border bg-black/20 px-3 py-2 text-sm outline-none focus:border-primary/50"
                    />
                    <button onClick={() => send(input)} disabled={loading || !input.trim()}
                      className="rounded-lg bg-primary/15 p-2 text-primary hover:bg-primary/25 disabled:opacity-40">
                      <Send className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              </>
            )}
          </aside>
        </div>
      )}
    </>
  );
}
