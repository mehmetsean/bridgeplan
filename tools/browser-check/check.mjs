import { chromium } from "playwright";
import { AxeBuilder } from "@axe-core/playwright";

const url = process.argv[2];
if (!url) {
  console.log("usage: node check.mjs <url>");
  process.exit(2);
}
const host = new URL(url).host;

const sizes = [
  { name: "desktop", width: 1366, height: 900 },
  { name: "phone", width: 390, height: 844 },
];

const answer = await fetch(new URL("data.json", url)).catch(() => null);
if (!answer || !answer.ok) {
  console.log("data.json could not be read from the given URL");
  process.exit(2);
}
const data = await answer.json();

const browser = await chromium.launch();
let problems = 0;
const fail = (message) => {
  problems += 1;
  console.log(`  FAIL ${message}`);
};

const grouped = (v) => Math.round(v).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
const levelWants = (value) => {
  const level = data.plans.by_level[value];
  return [
    ["#level-line", `Yearly budget ${grouped(level.yearly_budget)} USD`],
    ["#spend-table tbody tr:last-child", grouped(level.methods.milp.spend[0])],
    ["#solver-table", grouped(level.solver.objective)],
    ["#solver-table", level.solver.gap.toFixed(5)],
  ];
};
const originWants = (value) => {
  const entry = data.forecasts.reliability.find((e) => String(e.origin) === value);
  return [
    ["#reliability-chart", `Reliability chart for origin ${value}`],
    ["#reliability tbody tr:first-child", entry.bins[0].mean_pred.toFixed(4)],
    ["#reliability tbody tr:last-child", entry.bins[entry.bins.length - 1].mean_obs.toFixed(4)],
  ];
};

async function selectChanges(page, selectId, probe, wants) {
  const values = await page.$$eval(`#${selectId} option`, (o) => o.map((x) => x.value));
  const seen = new Set();
  const missing = [];
  for (const value of values) {
    await page.selectOption(`#${selectId}`, value);
    seen.add(await page.$eval(probe, (n) => n.outerHTML));
    for (const [selector, want] of wants(value)) {
      const html = await page.$eval(selector, (n) => n.outerHTML);
      if (!html.includes(want)) missing.push(`${selectId}=${value}: ${selector} lacks "${want}"`);
    }
  }
  const label = await page.$eval(`label[for="${selectId}"]`, (n) => n.textContent.trim());
  return { distinct: seen.size, label, count: values.length, missing };
}

async function tabStops(page) {
  const focusable = "a[href], button, input, select, textarea, [tabindex]:not([tabindex='-1'])";
  const wanted = await page.$$eval("select, [tabindex='0']", (nodes) => nodes.map((n) => n.id));
  const total = await page.$$eval(focusable, (nodes) => nodes.length);
  const reached = new Set();
  const key = () =>
    page.evaluate(() => {
      const n = document.activeElement;
      return n.id || `${n.tagName}:${Array.from(document.all).indexOf(n)}`;
    });
  await page.evaluate(() => document.body.focus());
  let first = null;
  for (let i = 0; i < total * 2 + 10; i++) {
    await page.keyboard.press("Tab");
    const now = await key();
    if (first === null) first = now;
    else if (now === first) break;
    reached.add(now);
  }
  return wanted.filter((id) => !reached.has(id));
}

for (const size of sizes) {
  const context = await browser.newContext({ viewport: { width: size.width, height: size.height } });
  const page = await context.newPage();
  const errors = [];
  const foreign = [];
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(msg.text());
  });
  page.on("pageerror", (err) => errors.push(err.message));
  page.on("request", (req) => {
    const u = new URL(req.url());
    if (u.protocol === "data:" || u.protocol === "about:") return;
    if (u.host !== host) foreign.push(req.url());
  });

  console.log(`== ${size.name} ${size.width}x${size.height}`);
  await page.goto(url, { waitUntil: "networkidle", timeout: 60000 });
  await page.waitForFunction(() => document.getElementById("status").textContent === "Numbers loaded.", null, { timeout: 15000 }).catch(() => {});
  const status = await page.$eval("#status", (n) => n.textContent);
  console.log(`status line: ${status}`);
  if (status !== "Numbers loaded.") fail("the numbers did not load");

  const level = await selectChanges(page, "level", "#share-chart", levelWants);
  console.log(`level select (${level.label}): ${level.distinct} different charts for ${level.count} options`);
  if (level.distinct !== level.count) fail("the budget level select did not change the chart for every option");
  const origin = await selectChanges(page, "origin", "#reliability-chart", originWants);
  console.log(`origin select (${origin.label}): ${origin.distinct} different charts for ${origin.count} options`);
  if (origin.distinct !== origin.count) fail("the origin select did not change the chart for every option");

  for (const m of [...level.missing, ...origin.missing]) fail(m);

  const missed = await tabStops(page);
  console.log(`controls and scroll boxes the Tab key does not reach: ${missed.length}`);
  for (const id of missed) console.log(`  ${id}`);
  if (missed.length > 0) fail("the keyboard does not reach every control");

  const unlabeled = await page.$$eval("select, input, textarea, button", (nodes) =>
    nodes.filter((n) => !(n.labels && n.labels.length)).length,
  );
  console.log(`controls without a label: ${unlabeled}`);
  if (unlabeled > 0) fail("a control has no label");

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  const cookies = (await context.cookies()).length;
  const axe = await new AxeBuilder({ page }).analyze();
  console.log(`console errors: ${errors.length}`);
  for (const e of errors) console.log(`  ${e}`);
  console.log(`requests to other hosts: ${foreign.length}`);
  for (const f of foreign) console.log(`  ${f}`);
  console.log(`cookies: ${cookies}`);
  console.log(`horizontal overflow: ${overflow ? "YES" : "no"}`);
  console.log(`axe violations: ${axe.violations.length}`);
  for (const v of axe.violations) console.log(`  ${v.impact} ${v.id}: ${v.help} (${v.nodes.length})`);

  problems += errors.length + foreign.length + cookies + (overflow ? 1 : 0) + axe.violations.length;
  await context.close();
}

await browser.close();
console.log(problems === 0 ? "RESULT: PASS" : "RESULT: FAIL");
process.exit(problems === 0 ? 0 : 1);
