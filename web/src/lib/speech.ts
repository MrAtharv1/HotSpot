function to12HourEn(hh: number, mm: number): string {
  const period = hh >= 12 && hh < 24 ? "PM" : "AM";
  const h12 = hh % 12 === 0 ? 12 : hh % 12;
  return mm === 0 ? `${h12} ${period}` : `${h12}:${String(mm).padStart(2, "0")} ${period}`;
}

function toHindiTime(hh: number, mm: number): string {
  const h12 = hh % 12 === 0 ? 12 : hh % 12;
  let part = "सुबह";
  if (hh >= 12 && hh < 16) part = "दोपहर";
  else if (hh >= 16 && hh < 20) part = "शाम";
  else if (hh >= 20) part = "रात";
  return mm === 0 ? `${part} ${h12} बजे` : `${part} ${h12} बजकर ${mm} मिनट`;
}

function cleanRawFormatting(text: string): string {
  return text
    .replace(/^\[(?:EN|HI[^\]]*)\]\s*/i, "")
    .replace(/\[[^\]]*\]/g, "")
    .replace(/[*`#]/g, "")
    .replace(/^\d+\.\s+/, "")
    .replace(/\b([A-Z]{2})-([A-Z0-9-]+)\b/g, (_m, head: string, tail: string) => {
      return `${head}, ${tail.split("-").join(", ")}`;
    })
    .replace(/\s+/g, " ")
    .trim();
}

export function formatForSpeech(lines: string[], lang: "en" | "hi"): string {
  const spokenLines = lines
    .map((raw) => {
      let s = cleanRawFormatting(raw);
      if (!s) return "";

      if (lang === "en") {
        s = s.replace(
          /\b(\d{1,2}):(\d{2})\s*[-–]\s*(\d{1,2}):(\d{2})\b/g,
          (_m, h1: string, m1: string, h2: string, m2: string) =>
            `${to12HourEn(Number(h1), Number(m1))} to ${to12HourEn(Number(h2), Number(m2))}`,
        );
        s = s.replace(/\b(\d{1,2}):(\d{2})\b/g, (_m, h: string, m: string) =>
          to12HourEn(Number(h), Number(m)),
        );
        s = s.replace(/(?:₹|\bRs\.?)\s*(\d[\d,]*(?:\.\d+)?)/gi, "$1 rupees");
        s = s.replace(/(\d+(?:\.\d+)?)\s*A\b/g, "$1 amps");
        s = s.replace(/(\d+(?:\.\d+)?)\s*°?C\b/g, "$1 degrees Celsius");
        s = s.replace(/<=/g, "under");
        s = s.replace(/>=/g, "at least");
        s = s.replace(/\bhrs?\b/gi, "hours");
        s = s.replace(/\best\./gi, "estimated");
        if (!/[.!?]$/.test(s)) s = `${s}.`;
        return s;
      }

      // Hindi natural spoken phrasing
      s = s.replace(
        /\b(\d{1,2}):(\d{2})\s*[-–]\s*(\d{1,2}):(\d{2})\b/g,
        (_m, h1: string, m1: string, h2: string, m2: string) =>
          `${toHindiTime(Number(h1), Number(m1))} से ${toHindiTime(Number(h2), Number(m2))} तक`,
      );
      s = s.replace(/\b(\d{1,2}):(\d{2})\b/g, (_m, h: string, m: string) =>
        toHindiTime(Number(h), Number(m)),
      );
      s = s.replace(/(?:₹|\bRs\.?)\s*(\d[\d,]*(?:\.\d+)?)/gi, "$1 रुपये");
      s = s.replace(/(\d+(?:\.\d+)?)\s*A\b/g, "$1 एम्पियर");
      s = s.replace(/(\d+(?:\.\d+)?)\s*°?C\b/g, "$1 डिग्री");
      s = s.replace(/<=/g, "से कम");
      s = s.replace(/\bPhase\s+([RYB])/gi, "फेज $1");
      if (!/[।.!?]$/.test(s)) s = `${s}।`;
      return s;
    })
    .filter(Boolean);

  return spokenLines.join(" ");
}

export function selectNaturalVoice(
  voices: SpeechSynthesisVoice[],
  lang: "en" | "hi",
): SpeechSynthesisVoice | null {
  const prefix = lang === "hi" ? "hi" : "en";
  const matching = voices.filter((v) => v.lang.toLowerCase().startsWith(prefix));
  if (matching.length === 0) return null;

  const scoreVoice = (v: SpeechSynthesisVoice): number => {
    let score = 0;
    const name = v.name.toLowerCase();
    const locale = v.lang.toLowerCase();
    if (lang === "hi" && locale === "hi-in") score += 20;
    if (lang === "en" && (locale === "en-in" || locale === "en-us" || locale === "en-gb")) {
      score += 15;
    }
    if (name.includes("natural")) score += 40;
    if (name.includes("google")) score += 35;
    if (name.includes("online")) score += 25;
    if (name.includes("neural")) score += 25;
    if (!v.localService) score += 10;
    return score;
  };

  return [...matching].sort((a, b) => scoreVoice(b) - scoreVoice(a))[0];
}
