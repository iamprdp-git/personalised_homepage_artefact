const { JSDOM } = require("jsdom");
const base = process.env.BASE_URL || "http://localhost:8000/";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failures = 0;
function check(name, cond, extra) { console.log((cond ? "PASS " : "FAIL ") + name + (extra ? "  [" + extra + "]" : "")); if (!cond) failures++; }

(async () => {
  const dom = await JSDOM.fromURL(base, {
    runScripts: "dangerously", resources: "usable", pretendToBeVisual: true,
    beforeParse(window) { window.fetch = (u, o) => fetch(new URL(u, base), o); },
  });
  const w = dom.window, d = w.document;
  await sleep(1500);
  const $ = (id) => d.getElementById(id);
  check("status shows online", $("status").textContent.startsWith("online"), $("status").textContent);
  check("customer dropdown filled", $("customer").options.length >= 3, String($("customer").options.length));
  check("personalised grid has 8 cards", $("grid-personal").children.length === 8);
  check("static grid has 8 cards", $("grid-static").children.length === 8);
  check("sub-heading names the segment", $("personal-sub").textContent.indexOf("new visitor") === 0, $("personal-sub").textContent);

  // click "View" on first personalised card
  $("grid-personal").querySelector("button").click();
  await sleep(800);
  check("log shows one event", $("log").children.length === 1, $("log").textContent);
  check("segment becomes light user after a click", $("personal-sub").textContent.indexOf("light user") === 0, $("personal-sub").textContent);
  const reasons = $("grid-personal").textContent;
  check("a 'You viewed this' reason appears", reasons.indexOf("You viewed this") >= 0);

  // switch mode and hide the static panel
  $("mode").value = "wis"; $("mode").dispatchEvent(new w.Event("change"));
  $("compare").checked = false; $("compare").dispatchEvent(new w.Event("change"));
  await sleep(800);
  check("static panel hidden when compare is off", $("panel-static").hidden === true);
  check("still 8 cards in personalised grid", $("grid-personal").children.length === 8);

  // choose a regular user
  const sel = $("customer");
  const idx = Array.from(sel.options).findIndex((o) => o.text.indexOf("Regular user") === 0);
  sel.value = sel.options[idx].value; sel.dispatchEvent(new w.Event("change"));
  await sleep(800);
  check("regular user segment shown", $("personal-sub").textContent.indexOf("regular user") === 0, $("personal-sub").textContent);
  check("log cleared on customer change", $("log").children.length === 0);

  // add to cart then reset
  $("grid-personal").querySelectorAll("button")[1].click();
  await sleep(800);
  check("cart click logged", $("log").textContent.indexOf("Added to cart") >= 0);
  $("reset").click();
  await sleep(800);
  check("reset clears log", $("log").children.length === 0 && !$("log-empty").hidden);
  const errored = $("status").classList.contains("error");
  check("no error state", !errored, $("status").textContent);
  w.close();
  console.log(failures === 0 ? "ALL UI CHECKS PASSED" : failures + " UI CHECK(S) FAILED");
  process.exit(failures === 0 ? 0 : 1);
})().catch((e) => { console.error("UI TEST CRASHED", e); process.exit(2); });
