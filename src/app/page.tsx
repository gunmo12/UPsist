"use client";

import { FormEvent, useState } from "react";

type RewriteResult = {
  correctedText: string;
  reasons: string[];
  detectedTone: string;
  recommendedTone: string;
};

type Example = {
  label: string;
  situation: string;
  message: string;
  recipient: string;
  purpose: string;
  tone: string;
};

const examples: Example[] = [
  {
    label: "교수님께 부탁",
    situation: "교수님께 과제 제출 기한을 하루 미뤄 달라고 부탁해야 한다.",
    message: "교수님 저 내일까지 못할 것 같은데 하루만 미뤄주시면 안돼요?",
    recipient: "교수님",
    purpose: "부탁",
    tone: "정중하게",
  },
  {
    label: "친구 약속 거절",
    situation: "친한 친구가 오늘 저녁에 만나자고 했지만 이미 일정이 있다.",
    message: "오늘은 안 될 듯 다음에 보자",
    recipient: "친구",
    purpose: "거절",
    tone: "부드럽게",
  },
  {
    label: "팀원에게 요청",
    situation: "팀 프로젝트 자료가 아직 공유되지 않아 팀원에게 전달을 요청해야 한다.",
    message: "자료 아직 안 올렸던데 빨리 좀 올려줘",
    recipient: "팀원",
    purpose: "요청",
    tone: "간결하고 정중하게",
  },
];

export default function Home() {
  const [situation, setSituation] = useState("");
  const [message, setMessage] = useState("");
  const [recipient, setRecipient] = useState("교수님");
  const [purpose, setPurpose] = useState("부탁");
  const [tone, setTone] = useState("정중하게");
  const [result, setResult] = useState<RewriteResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);

  function applyExample(example: Example) {
    setSituation(example.situation);
    setMessage(example.message);
    setRecipient(example.recipient);
    setPurpose(example.purpose);
    setTone(example.tone);
    setResult(null);
    setError("");
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setCopied(false);

    if (!situation.trim() || !message.trim()) {
      setError("대화 상황과 전달할 말을 모두 입력해 주세요.");
      return;
    }

    setLoading(true);
    try {
      const response = await fetch("/api/rewrite", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ situation, message, recipient, purpose, tone }),
      });
      const payload = (await response.json()) as RewriteResult & { message?: string };

      if (!response.ok) {
        throw new Error(payload.message || "교정 중 문제가 발생했습니다.");
      }

      setResult(payload);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "교정 중 문제가 발생했습니다.");
    } finally {
      setLoading(false);
    }
  }

  async function copyResult() {
    if (!result) return;
    await navigator.clipboard.writeText(result.correctedText);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1_800);
  }

  return (
    <main>
      <header className="site-header">
        <a className="brand" href="#top" aria-label="UPsist 홈">
          <span className="brand-mark" aria-hidden="true">U</span>
          <span>UPsist</span>
        </a>
        <span className="header-caption">AI 상황별 말투 교정</span>
      </header>

      <section className="hero" id="top">
        <div className="eyebrow"><span /> 말하기 전, 한 번 더 자연스럽게</div>
        <h1>마음은 그대로,<br /><em>말은 더 알맞게.</em></h1>
        <p>어떤 상황인지 알려주세요. 상대방과 목적을 헤아려<br className="desktop-break" /> 내 말을 자연스럽게 다듬어 드릴게요.</p>
      </section>

      <section className="workspace" aria-label="말투 교정 도구">
        <form className="input-panel" onSubmit={handleSubmit}>
          <div className="panel-heading">
            <span className="step-number">01</span>
            <div>
              <h2>상황과 말을 들려주세요</h2>
              <p>구체적으로 적을수록 더 자연스러운 결과를 얻을 수 있어요.</p>
            </div>
          </div>

          <div className="examples" aria-label="예시 불러오기">
            <span>예시</span>
            {examples.map((example) => (
              <button type="button" key={example.label} onClick={() => applyExample(example)}>
                {example.label}
              </button>
            ))}
          </div>

          <label className="field">
            <span className="field-label">지금 어떤 상황인가요? <b>필수</b></span>
            <textarea
              value={situation}
              onChange={(event) => setSituation(event.target.value)}
              placeholder="예: 교수님께 과제 제출 기한을 하루 미뤄 달라고 부탁해야 해요."
              maxLength={800}
              rows={3}
            />
            <small>{situation.length} / 800</small>
          </label>

          <label className="field">
            <span className="field-label">어떤 말을 전하고 싶나요? <b>필수</b></span>
            <textarea
              value={message}
              onChange={(event) => setMessage(event.target.value)}
              placeholder="평소 말하듯 편하게 입력해 보세요."
              maxLength={1_000}
              rows={4}
            />
            <small>{message.length} / 1,000</small>
          </label>

          <div className="select-grid">
            <label className="field">
              <span className="field-label">대화 상대</span>
              <select value={recipient} onChange={(event) => setRecipient(event.target.value)}>
                <option>교수님</option><option>직장 상사</option><option>팀원</option>
                <option>친구</option><option>고객</option><option>처음 보는 사람</option>
              </select>
            </label>
            <label className="field">
              <span className="field-label">전달 목적</span>
              <select value={purpose} onChange={(event) => setPurpose(event.target.value)}>
                <option>부탁</option><option>요청</option><option>사과</option>
                <option>거절</option><option>문의</option><option>감사</option><option>안내</option>
              </select>
            </label>
            <label className="field">
              <span className="field-label">원하는 말투</span>
              <select value={tone} onChange={(event) => setTone(event.target.value)}>
                <option>정중하게</option><option>부드럽게</option><option>자연스럽게</option>
                <option>간결하게</option><option>친근하게</option><option>간결하고 정중하게</option>
              </select>
            </label>
          </div>

          {error && <div className="error-message" role="alert">{error}</div>}

          <button className="submit-button" type="submit" disabled={loading}>
            {loading ? <><span className="spinner" /> 문장을 다듬고 있어요</> : <>말투 다듬기 <span>→</span></>}
          </button>
          <p className="privacy-note">입력 내용은 결과 생성에만 사용하며 UPsist 서버에 저장하지 않습니다.</p>
        </form>

        <aside className={`result-panel ${result ? "has-result" : ""}`} aria-live="polite">
          <div className="panel-heading result-heading">
            <span className="step-number">02</span>
            <div>
              <h2>이렇게 말해보세요</h2>
              <p>의도는 유지하고, 상황에 맞게 다듬었어요.</p>
            </div>
          </div>

          {!result && !loading && (
            <div className="empty-result">
              <div className="speech-illustration" aria-hidden="true">
                <span className="bubble bubble-one">···</span>
                <span className="bubble bubble-two">✓</span>
              </div>
              <h3>다듬어진 문장이<br />여기에 나타나요</h3>
              <p>왼쪽의 내용을 채운 뒤<br />‘말투 다듬기’를 눌러주세요.</p>
            </div>
          )}

          {loading && (
            <div className="empty-result loading-result">
              <div className="loading-orbit"><span /></div>
              <h3>상황과 의도를<br />함께 살펴보고 있어요</h3>
            </div>
          )}

          {result && !loading && (
            <div className="result-content">
              <div className="tone-row">
                <span>{result.detectedTone}</span><b>→</b><span className="recommended">{result.recommendedTone}</span>
              </div>
              <blockquote>{result.correctedText}</blockquote>
              <button className="copy-button" type="button" onClick={copyResult}>
                {copied ? "복사했어요 ✓" : "문장 복사하기"}
              </button>
              <div className="reason-box">
                <h3>이렇게 다듬었어요</h3>
                <ul>{result.reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>
              </div>
            </div>
          )}
        </aside>
      </section>

      <footer><strong>UPsist</strong><span>당신의 말을, 더 당신답게.</span><small>AI의 제안은 중요한 대화 전에 한 번 더 확인해 주세요.</small></footer>
    </main>
  );
}
