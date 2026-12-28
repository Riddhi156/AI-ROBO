"use strict";
const $ = (id) => document.getElementById(id);
const money = (n) => n.toLocaleString("en-US", { style: "currency", currency: "USD" });
const pct = (n, d = 1) => `${(n * 100).toFixed(d)}%`;
const START = { cash: 10000, holdings: {} };

async function api(path, body) {
  const response = await fetch(path, body && {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

function table(element, head, rows) {
  element.replaceChildren(...[head, ...rows].map((cells, i) => {
    const tr = document.createElement("tr");
    tr.append(...cells.map((text) => {
      const cell = document.createElement(i ? "td" : "th");
      cell.textContent = text;
      return cell;
    }));
    return tr;
  }));
}

async function optimise(event) {
  event?.preventDefault();
  try {
    const p = await api("/api/portfolio", { amount: $("amount").value, risk: $("risk").value });
    $("summary").textContent =
      `${p.holdings.length} stocks · estimated volatility ${pct(p.estimated_volatility, 0)} a year`
      + ` · test backtest Sharpe ${p.backtest.sharpe.toFixed(2)}`;
    table($("holdings"), ["Stock", "Sector", "Weight", "Amount", "Shares"],
      p.holdings.map((h) =>
        [h.ticker, h.sector, pct(h.weight), money(h.dollars), h.shares.toFixed(3)]));
  } catch (error) {
    $("summary").textContent = error.message;
    $("holdings").replaceChildren();
  }
}

function loadAccount() {
  try {
    const saved = JSON.parse(localStorage.getItem("account"));
    if (saved && typeof saved.cash === "number" && saved.holdings) return saved;
  } catch { /* corrupted storage: start again */ }
  return START;
}

function showAccount() {
  const { cash, holdings } = loadAccount();
  const names = Object.keys(holdings);
  $("account").textContent = `Cash ${money(cash)} · ${names.length} positions`
    + (names.length ? `: ${names.join(", ")}` : "");
}

async function trade() {
  $("trade").disabled = true;
  try {
    const result = await api("/api/trade", { ...loadAccount(), risk: $("risk").value });
    localStorage.setItem("account",
      JSON.stringify({ cash: result.cash, holdings: result.holdings }));
    showAccount();
    table($("orders"), ["Order (simulated)", "Shares", "Price", "Value"],
      result.orders.map((o) =>
        [`${o.side} ${o.ticker}`, o.shares.toFixed(3), money(o.price), money(o.value)]));
    if (!result.orders.length) $("account").textContent += " · already on target";
  } catch (error) {
    $("account").textContent = error.message;
  } finally {
    $("trade").disabled = false;
  }
}

function drawChart(curve, testStart) {
  const colours = ["var(--s1)", "var(--s2)", "var(--s3)"];
  const names = Object.keys(curve.series);
  const values = names.flatMap((n) => curve.series[n]);
  const low = Math.min(...values, 0), high = Math.max(...values);
  const x = (i) => 55 + (i / (curve.dates.length - 1)) * 835;
  const y = (v) => 310 - ((v - low) / (high - low)) * 295;
  const make = (tag, attrs, text) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
    if (text) node.textContent = text;
    return node;
  };
  const nodes = [];
  for (let i = 0; i <= 4; i++) {
    const v = low + ((high - low) * i) / 4;
    nodes.push(make("line", { x1: 55, x2: 890, y1: y(v), y2: y(v), stroke: "var(--line)" }));
    nodes.push(make("text", { x: 48, y: y(v) + 4, "text-anchor": "end" }, pct(v, 0)));
  }
  curve.dates.forEach((d, i) => {
    if (i && x(i) < 870 && d.slice(0, 4) !== curve.dates[i - 1].slice(0, 4)) {
      nodes.push(make("text", { x: x(i), y: 330, "text-anchor": "middle" }, d.slice(0, 4)));
    }
  });
  const split = curve.dates.findIndex((d) => d >= testStart);
  nodes.push(make("line", { x1: x(split), x2: x(split), y1: 15, y2: 310,
    stroke: "var(--muted)", "stroke-dasharray": "4 4" }));
  names.forEach((name, i) => {
    const points = curve.series[name].map((v, j) => `${x(j)},${y(v)}`).join(" ");
    const line = make("polyline", { points, fill: "none", stroke: colours[i], "stroke-width": 2 });
    line.append(make("title", {}, `${name}: ${pct(curve.series[name].at(-1), 0)}`));
    nodes.push(line);
  });
  $("chart").replaceChildren(...nodes);
  $("legend").replaceChildren(...names.map((name, i) => {
    const item = document.createElement("span");
    const key = document.createElement("i");
    key.style.background = colours[i];
    item.append(key, `${name} ${pct(curve.series[name].at(-1), 0)}`);
    return item;
  }));
}

function say(text, who) {
  const bubble = document.createElement("div");
  bubble.className = who;
  bubble.textContent = text;
  $("log").append(bubble);
  $("log").scrollTop = $("log").scrollHeight;
}

async function ask(event) {
  event.preventDefault();
  const message = $("message").value.trim();
  if (!message) return;
  $("message").value = "";
  say(message, "me");
  try {
    say((await api("/api/chat", { message })).reply, "bot");
  } catch (error) {
    say(error.message, "bot");
  }
}

/* When a Dialogflow agent is configured, add Google's messenger widget as well. */
function addDialogflow(agentId) {
  if (!agentId) return;
  const script = document.createElement("script");
  script.src = "https://www.gstatic.com/dialogflow-console/fast/messenger/bootstrap.js?v=1";
  const messenger = document.createElement("df-messenger");
  messenger.setAttribute("agent-id", agentId);
  messenger.setAttribute("chat-title", "Robo Advisor");
  messenger.setAttribute("language-code", "en");
  document.body.append(script, messenger);
}

async function start() {
  $("form").addEventListener("submit", optimise);
  $("ask").addEventListener("submit", ask);
  $("trade").addEventListener("click", trade);
  $("reset").addEventListener("click", () => {
    localStorage.removeItem("account");
    $("orders").replaceChildren();
    showAccount();
  });
  showAccount();
  say("Hi! Ask for a portfolio, about a stock, or how the strategy has performed.", "bot");
  optimise();
  api("/api/chat").then((c) => addDialogflow(c.dialogflow_agent_id)).catch(() => {});
  try {
    const data = await api("/api/insights");
    $("meta").textContent = `Data to ${data.as_of} · model: ${data.model} · 50 large US companies`;
    drawChart(data.curve, data.test_start);
    table($("performance"), ["Held-out test", "Return a year", "Volatility", "Sharpe", "Worst fall"],
      Object.entries(data.performance).map(([name, p]) =>
        [name, pct(p.test.cagr), pct(p.test.volatility), p.test.sharpe.toFixed(2),
          pct(p.test.max_drawdown)]));
  } catch (error) {
    $("meta").textContent = error.message;
  }
}

start();
