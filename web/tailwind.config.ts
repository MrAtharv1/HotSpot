import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    colors: {
      transparent: "transparent",
      current: "currentColor",
      bg0: "var(--bg0)",
      bg1: "var(--bg1)",
      bg2: "var(--bg2)",
      line: "var(--border)",
      ink: {
        primary: "var(--text-primary)",
        secondary: "var(--text-secondary)",
        tertiary: "var(--text-tertiary)",
      },
      heat: {
        amber: "#F2B84B",
        vermilion: "#FF5A36",
      },
      safe: {
        teal: "#5FB8A6",
      },
    },
    fontFamily: {
      sans: ["'Geist Variable'", "system-ui", "sans-serif"],
      mono: ["'Geist Mono Variable'", "ui-monospace", "monospace"],
    },
    fontSize: {
      "12": ["12px", { lineHeight: "16px" }],
      "13": ["13px", { lineHeight: "18px" }],
      "15": ["15px", { lineHeight: "22px" }],
      "20": ["20px", { lineHeight: "26px" }],
      "32": ["32px", { lineHeight: "38px", letterSpacing: "-0.025em" }],
      "64": ["64px", { lineHeight: "68px", letterSpacing: "-0.025em" }],
    },
    borderRadius: {
      none: "0px",
      sm6: "6px",
      lg10: "10px",
      full: "9999px",
    },
    boxShadow: {
      none: "none",
    },
    extend: {},
  },
  plugins: [],
};

export default config;
