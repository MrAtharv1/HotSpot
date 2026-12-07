import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";
import YAML from "yaml";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(WEB_ROOT, "..");
const SRC_ROOT = path.join(WEB_ROOT, "src");
const CLAIMS_PATH = path.join(REPO_ROOT, "claims.yaml");

function walkTsxFiles(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "data" || entry.name === "node_modules") continue;
      walkTsxFiles(full, out);
    } else if (entry.name.endsWith(".tsx") || entry.name.endsWith(".ts") || entry.name.endsWith(".css")) {
      out.push(full);
    }
  }
  return out;
}

function loadClaimIds() {
  if (!fs.existsSync(CLAIMS_PATH)) {
    throw new Error(`Missing claims ledger at ${CLAIMS_PATH}`);
  }
  const parsed = YAML.parse(fs.readFileSync(CLAIMS_PATH, "utf-8"));
  const ids = new Set();
  for (const c of parsed?.claims ?? []) {
    if (c?.id) ids.add(String(c.id));
  }
  return ids;
}

const BANNED_STYLE_PATTERNS = [
  { name: "rounded-2xl", regex: /\brounded-2xl\b/g },
  { name: "rounded-xl", regex: /\brounded-xl\b/g },
  { name: "shadow-utility", regex: /\bshadow-(?!none\b)[a-z0-9[\]-]+/g },
  { name: "box-shadow-css", regex: /\bbox-shadow\s*:/g },
  { name: "backdrop-blur", regex: /\bbackdrop-blur\b/g },
  { name: "gradient-bg-text", regex: /\b(bg-gradient-|linear-gradient|radial-gradient|bg-clip-text|text-transparent)\b/g },
  { name: "banned-palette", regex: /\b(?:text|bg|border|stroke|fill)-(?:indigo|purple|violet|blue|pink|fuchsia|cyan|emerald|lime|sky)-\d+\b/g },
  { name: "emoji", regex: /[\u{1F300}-\u{1FAFF}]/gu },
  { name: "filler-welcome", regex: /\bWelcome back\b/gi },
];

const NUMERIC_ALLOW_PROPS = new Set([
  "strokeWidth",
  "size",
  "min",
  "max",
  "step",
  "tabIndex",
  "colSpan",
  "rowSpan",
  "viewBox",
  "d",
  "points",
  "x",
  "y",
  "x1",
  "x2",
  "y1",
  "y2",
  "cx",
  "cy",
  "r",
  "rx",
  "ry",
  "width",
  "height",
  "strokeDasharray",
  "offset",
  "delay",
  "duration",
]);

function getPropName(attr) {
  return attr?.name?.text ?? "";
}

function main() {
  const claimIds = loadClaimIds();
  const files = walkTsxFiles(SRC_ROOT);
  const errors = [];

  for (const file of files) {
    const rel = path.relative(WEB_ROOT, file).replace(/\\/g, "/");
    const content = fs.readFileSync(file, "utf-8");

    for (const pat of BANNED_STYLE_PATTERNS) {
      const m = content.match(pat.regex);
      if (m) {
        errors.push(`${rel}: banned pattern [${pat.name}] matched (${m.slice(0, 3).join(", ")})`);
      }
    }

    if (!file.endsWith(".tsx")) continue;

    const sf = ts.createSourceFile(file, content, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);

    function visit(node) {
      // 1. Validate every <Claim id="..." /> against claims.yaml
      if (ts.isJsxOpeningLikeElement(node) && node.tagName.getText(sf) === "Claim") {
        let idVal = null;
        for (const attr of node.attributes.properties) {
          if (ts.isJsxAttribute(attr) && getPropName(attr) === "id") {
            if (attr.initializer && ts.isStringLiteral(attr.initializer)) {
              idVal = attr.initializer.text;
            }
          }
        }
        if (!idVal) {
          errors.push(`${rel}: <Claim /> missing string literal id attribute`);
        } else if (!claimIds.has(idVal)) {
          errors.push(`${rel}: <Claim id="${idVal}" /> not found in claims.yaml`);
        }
      }

      // 2. Enforce strokeWidth={1.5} on Lucide icons (any JSX element imported from lucide-react)
      if (ts.isJsxText(node)) {
        const cleaned = node.text.trim();
        if (cleaned && /\d/.test(cleaned)) {
          errors.push(`${rel}:${sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1}: unbound numeric literal in JSX text: "${cleaned}"`);
        }
      }

      // 3. Reject direct numeric literals inside JSX children ({123} or {"97.8%"})
      if (ts.isJsxExpression(node) && node.expression) {
        const parent = node.parent;
        const isJsxChild =
          ts.isJsxElement(parent) || ts.isJsxFragment(parent);
        if (isJsxChild) {
          if (ts.isNumericLiteral(node.expression)) {
            const val = node.expression.text;
            errors.push(`${rel}:${sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1}: hardcoded numeric expression {${val}} in JSX children`);
          } else if (ts.isStringLiteral(node.expression) && /\d/.test(node.expression.text)) {
            errors.push(`${rel}:${sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1}: hardcoded numeric string {"${node.expression.text}"} in JSX children`);
          }
        } else if (ts.isJsxAttribute(parent)) {
          const propName = getPropName(parent);
          if (
            propName &&
            !NUMERIC_ALLOW_PROPS.has(propName) &&
            ts.isStringLiteral(node.expression) &&
            /%|₹|lakh|crore/i.test(node.expression.text)
          ) {
            errors.push(`${rel}: unbound metric literal in prop ${propName}`);
          }
        }
      }

      ts.forEachChild(node, visit);
    }

    visit(sf);

    // Check lucide-react imports all specify strokeWidth={1.5} where used
    const lucideMatch = content.match(/import\s+\{([^}]+)\}\s+from\s+["']lucide-react["']/);
    if (lucideMatch) {
      const iconNames = lucideMatch[1]
        .split(",")
        .map((s) => s.trim().split(/\s+as\s+/).pop()?.trim())
        .filter((s) => s && /^[A-Z]/.test(s));
      for (const icon of iconNames) {
        const tagRegex = new RegExp(`<${icon}\\b([^/>]*)/?>`, "g");
        let tm;
        while ((tm = tagRegex.exec(content)) !== null) {
          if (!/strokeWidth=\{1\.5\}/.test(tm[1])) {
            errors.push(`${rel}: <${icon} /> must set strokeWidth={1.5}`);
          }
        }
      }
    }
  }

  if (errors.length > 0) {
    console.error("HOTSPOT BUILD GUARD FAILED:");
    for (const err of errors) {
      console.error(`  - ${err}`);
    }
    process.exit(1);
  }

  console.log(`Claim & design guard passed (${files.length} files, ${claimIds.size} verified claims).`);
}

main();
