"use strict";

// All text is inserted with textContent, never innerHTML, so titles from the
// dataset or API can't inject markup.

const $ = (id) => document.getElementById(id);
const liked = new Map(); // movie_id -> title

function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  Object.assign(node, props);
  for (const child of children) node.append(child);
  return node;
}

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
  }
  return res.json();
}

function setStatus(text) { $("status").textContent = text; }

// ----- tabs ------------------------------------------------------------------
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => {
      t.classList.toggle("active", t === tab);
      t.setAttribute("aria-selected", String(t === tab));
    });
    $("tab-new").classList.toggle("hidden", tab.dataset.tab !== "new");
    $("tab-existing").classList.toggle("hidden", tab.dataset.tab !== "existing");
  });
});

// ----- search & liked list ---------------------------------------------------
let searchTimer;
$("search").addEventListener("input", (event) => {
  clearTimeout(searchTimer);
  const q = event.target.value.trim();
  if (!q) { $("results").replaceChildren(); return; }
  searchTimer = setTimeout(async () => {
    try {
      const movies = await api(`/movies/search?q=${encodeURIComponent(q)}&limit=8`);
      $("results").replaceChildren(...movies.map(resultRow));
      if (!movies.length) $("results").append(el("li", { textContent: "No matches" }));
    } catch (err) { setStatus(err.message); }
  }, 200);
});

function resultRow(movie) {
  const add = el("button", { className: "add", textContent: liked.has(movie.movie_id) ? "Added" : "+ Add" });
  add.addEventListener("click", () => {
    liked.set(movie.movie_id, movie.title);
    add.textContent = "Added";
    renderLiked();
  });
  return el("li", {}, [el("span", {}, [movie.title, " ", el("small", { textContent: movie.genres.join(", ") })]), add]);
}

function renderLiked() {
  const chips = [...liked].map(([id, title]) => {
    const remove = el("button", { textContent: "×", title: `Remove ${title}` });
    remove.setAttribute("aria-label", `Remove ${title}`);
    remove.addEventListener("click", () => { liked.delete(id); renderLiked(); });
    return el("span", { className: "chip" }, [title, remove]);
  });
  $("liked").replaceChildren(...chips);
  $("recommend").disabled = liked.size === 0;
}

// ----- results ---------------------------------------------------------------
function card(movie) {
  const title = el("h3", {}, [movie.title.replace(/\s*\(\d{4}\)\s*$/, ""), " "]);
  if (movie.year) title.append(el("span", { className: "year", textContent: `(${movie.year})` }));
  const genres = el("div", { className: "genres" }, movie.genres.map((g) => el("span", { textContent: g })));
  const parts = [title, genres];
  if (movie.because) {
    parts.push(el("p", { className: "because" }, ["Because you liked ", el("b", { textContent: movie.because })]));
  }
  const more = el("button", { textContent: "More like this" });
  more.addEventListener("click", () => show(`Movies like ${movie.title}`, api(`/movies/${movie.movie_id}/similar?k=12`)));
  const links = el("div", { className: "links" }, [more]);
  if (movie.imdb_url) links.append(el("a", { href: movie.imdb_url, textContent: "IMDb", target: "_blank", rel: "noopener noreferrer" }));
  parts.push(links);
  return el("article", { className: "card" }, parts);
}

async function show(heading, request) {
  setStatus("Finding films…");
  try {
    const movies = await request;
    $("heading").textContent = heading;
    $("heading").classList.remove("hidden");
    $("cards").replaceChildren(...movies.map(card));
    setStatus("");
    $("heading").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) { setStatus(err.message); }
}

$("recommend").addEventListener("click", () => {
  const body = JSON.stringify({ liked_movie_ids: [...liked.keys()], k: 12 });
  show("Recommended for you", api("/recommendations", { method: "POST", headers: { "Content-Type": "application/json" }, body }));
});

$("recommend-user").addEventListener("click", () => {
  const id = Number($("user").value);
  show(`Recommended for user ${id}`, api(`/users/${id}/recommendations?k=12`));
});
