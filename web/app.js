"use strict";

const K = 8;
const state = { customers: [], userId: null, mode: "ml", compare: true, log: [] };
const $ = (id) => document.getElementById(id);

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (e) { /* keep status text */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function categoryLabel(item) {
  if (item.category_code) {
    const parts = item.category_code.split(".");
    return parts[parts.length - 1].replace(/_/g, " ");
  }
  return "category " + item.category_id.slice(-4);
}

function tileColour(item) {
  const hue = Number(item.category_id.slice(-6)) % 360;
  return "hsl(" + hue + ", 55%, 88%)";
}

function renderCard(item) {
  const card = el("article", "card");
  const tile = el("div", "tile");
  tile.style.background = tileColour(item);
  tile.appendChild(el("span", "rank", "#" + item.rank));
  tile.appendChild(el("span", "cat", categoryLabel(item)));
  card.appendChild(tile);

  const body = el("div", "body");
  body.appendChild(el("div", "brand-line", item.brand === "unknown" ? "Unbranded" : item.brand));
  body.appendChild(el("div", "price", "Price " + item.price.toFixed(2)));

  const badges = el("div", "badges");
  item.reasons.forEach((reason) => {
    badges.appendChild(el("span", reason.indexOf("You") === 0 ? "badge you" : "badge", reason));
  });
  body.appendChild(badges);

  const actions = el("div", "actions");
  const view = el("button", "", "View");
  view.type = "button";
  view.addEventListener("click", () => sendEvent(item.product_id, "view"));
  const cart = el("button", "", "Add to cart");
  cart.type = "button";
  cart.addEventListener("click", () => sendEvent(item.product_id, "cart"));
  actions.appendChild(view);
  actions.appendChild(cart);
  body.appendChild(actions);

  card.appendChild(body);
  return card;
}

function renderGrid(gridId, data) {
  const grid = $(gridId);
  grid.replaceChildren();
  data.items.forEach((item) => grid.appendChild(renderCard(item)));
}

function renderLog() {
  const list = $("log");
  list.replaceChildren();
  state.log.forEach((entry) => list.appendChild(el("li", "", entry)));
  $("log-empty").hidden = state.log.length > 0;
}

async function refresh() {
  const uid = encodeURIComponent(state.userId);
  const personalReq = api("/api/recommend?user_id=" + uid + "&mode=" + state.mode + "&k=" + K);
  const staticReq = state.compare ? api("/api/recommend?user_id=" + uid + "&mode=static&k=" + K) : Promise.resolve(null);
  const [personal, stat] = await Promise.all([personalReq, staticReq]);

  renderGrid("grid-personal", personal);
  $("personal-title").textContent = "Personalised homepage";
  $("personal-sub").textContent = personal.segment + " | " + personal.history_events +
    " events in the last 7 days | " + personal.latency_ms.toFixed(1) + " ms";

  $("panel-static").hidden = !state.compare;
  $("panels").classList.toggle("single", !state.compare);
  if (stat) renderGrid("grid-static", stat);
  renderLog();
}

async function sendEvent(productId, type) {
  try {
    await api("/api/events", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: state.userId, product_id: productId, event_type: type }),
    });
    state.log.push((type === "cart" ? "Added to cart: product " : "Viewed: product ") + productId);
    await refresh();
  } catch (err) {
    $("status").textContent = "error: " + err.message;
    $("status").classList.add("error");
  }
}

async function resetSession() {
  await api("/api/reset?user_id=" + encodeURIComponent(state.userId), { method: "POST" });
  state.log = [];
  await refresh();
}

async function init() {
  try {
    const health = await api("/api/health");
    $("status").textContent = "online | " + health.n_products.toLocaleString() + " products | as of " + health.cutoff;
    const data = await api("/api/customers");
    state.customers = data.customers;
    const select = $("customer");
    state.customers.forEach((c) => {
      const option = el("option", "", c.label);
      option.value = c.id;
      select.appendChild(option);
    });
    state.userId = state.customers[0].id;

    select.addEventListener("change", async () => { state.userId = select.value; state.log = []; await refresh(); });
    $("mode").addEventListener("change", async (e) => { state.mode = e.target.value; await refresh(); });
    $("compare").addEventListener("change", async (e) => { state.compare = e.target.checked; await refresh(); });
    $("reset").addEventListener("click", resetSession);

    await refresh();
  } catch (err) {
    $("status").textContent = "error: " + err.message;
    $("status").classList.add("error");
  }
}

init();
