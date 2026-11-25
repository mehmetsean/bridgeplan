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

const browser = await chromium.launch();
let problems = 0;
const fail = (message) => {
  problems += 1;
  console.log(`  FAIL ${message}`);
};

async function selectChanges(page, selectId, probe) {
  const values = await page.$$eval(`#${selectId} option`, (o) => o.map((x) => x.value));
  const seen = new Set();
  for (const value of values) {
    await page.selectOption(`#${selectId}`, value);
    seen.add(await page.$eval(probe, (n) => n.outerHTML));
  }
  const label = await page.$eval(`label[for="${selectId}"]`, (n) => n.textContent.trim());
  return { distinct: seen.size, label, count: values.length };
}

async function tabStops(page) {
  const wanted = await page.$$eval("select, [tabindex='0']", (nodes) => nodes.map((n) => n.id));
  const reached = new Set();
  await page.evaluate(() => document.body.focus());
  for (let i = 0; i < wanted.length + 20; i++) {
    await page.keyboard.press("Tab");
    reached.add(await page.evaluate(() => document.activeElement.id));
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

  const level = await selectChanges(page, "level", "#share-chart");
  console.log(`level select (${level.label}): ${level.distinct} different charts for ${level.count} options`);
  if (level.distinct !== level.count) fail("the budget level select did not change the chart for every option");
  const origin = await selectChanges(page, "origin", "#reliability-chart");
  console.log(`origin select (${origin.label}): ${origin.distinct} different charts for ${origin.count} options`);
  if (origin.distinct !== origin.count) fail("the origin select did not change the chart for every option");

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
