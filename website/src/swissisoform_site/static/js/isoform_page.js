// website/src/swissisoform_site/static/js/isoform_page.js
//
// V2 isoform page interaction:
//   - Evidence tiles: clicking a tile head opens a single <dialog> modal
//     containing the tile's body content (cloned from its <template>).
//     The 12-tile grid stays unchanged underneath — no DOM reflow.
//     Modal closes on Esc (native), the X button, or backdrop click.
//   - Conservation panel: draws the per-residue track and the species tree
//     from the figure JSON the server embeds (#conservation-figures), once the
//     deferred Plotly bundle has loaded. No-op if the panel has no figures.

(function () {
  // Evidence modal lightbox
  const modal = document.getElementById("evidence-modal");
  const modalTitle = document.getElementById("evidence-modal-title");
  const modalBody = document.getElementById("evidence-modal-body");
  const modalClose = document.querySelector(".evidence-modal-close");

  function openModal(tile) {
    if (!modal || !modalTitle || !modalBody) return;
    const label = tile.querySelector(".tile-label")?.textContent.trim() || "Evidence";
    const id = tile.querySelector(".tile-id")?.textContent.trim() || "";
    modalTitle.textContent = id ? `${id} · ${label}` : label;
    // The SAE card carries wide multi-column tables — give it a roomier modal.
    modal.classList.toggle("evidence-modal-wide", tile.classList.contains("sae-tile"));
    modalBody.innerHTML = "";
    const tpl = tile.querySelector("template.tile-body-template");
    if (tpl) {
      modalBody.appendChild(tpl.content.cloneNode(true));
      // Template content is inert until cloned here — wire sorting + expanders on the clone.
      makeVariantTablesSortable(modalBody);
      wireSaeExpanders(modalBody);
    }
    if (typeof modal.showModal === "function") {
      modal.showModal();
    } else {
      modal.setAttribute("open", "");
    }
  }

  function closeModal() {
    if (!modal) return;
    if (typeof modal.close === "function") modal.close();
    else modal.removeAttribute("open");
    if (modalBody) modalBody.innerHTML = "";
  }

  document.querySelectorAll(".evidence-tile .tile-head").forEach((head) => {
    head.addEventListener("click", () => {
      const tile = head.closest(".evidence-tile");
      if (tile) openModal(tile);
    });
  });

  modalClose?.addEventListener("click", closeModal);
  // Click outside (on backdrop): native <dialog> dispatches a click event
  // whose target is the dialog itself when the user clicks the backdrop.
  modal?.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });
  // Esc is handled natively by <dialog>; clear body when it closes.
  modal?.addEventListener("close", () => {
    if (modalBody) modalBody.innerHTML = "";
  });

  // Conservation figures. Plotly is a deferred script, so it may not exist yet
  // when this (non-deferred) script runs; deferred scripts finish before
  // DOMContentLoaded, so wait for that, then poll as the gene page does.
  function renderConservation() {
    const blob = document.getElementById("conservation-figures");
    if (!blob) return;
    const figs = JSON.parse(blob.textContent);
    Object.keys(figs).forEach((divId) => {
      const fig = figs[divId];
      if (fig && document.getElementById(divId)) {
        // No modebar: on this page it stacks into a column over the track's right
        // axis. Drag still zooms, a double click resets, the legend toggles.
        Plotly.react(divId, fig.data, fig.layout, { responsive: true, displayModeBar: false });
      }
    });
  }
  if (document.getElementById("conservation-figures")) {
    if (window.Plotly) renderConservation();
    else {
      document.addEventListener("DOMContentLoaded", () => {
        if (window.Plotly) { renderConservation(); return; }
        const t = setInterval(() => {
          if (window.Plotly) { clearInterval(t); renderConservation(); }
        }, 30);
      });
    }
  }

  // Sortable variant tables. Each column header toggles asc/desc; missing/empty
  // sort keys always sink to the bottom. Keys come from each cell's data-sort
  // (raw number or lowercased text), not the rendered string.
  function makeVariantTablesSortable(root) {
    (root || document).querySelectorAll("table.js-sortable").forEach((table) => {
      const tbody = table.querySelector("tbody");
      const heads = Array.prototype.slice.call(table.querySelectorAll("thead th.sortable"));
      if (!tbody || !heads.length) return;

      function sortBy(th, colIndex) {
        const isNum = th.getAttribute("data-sort-type") === "num";
        // asc → desc → asc; a fresh column starts ascending.
        const dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
        heads.forEach((h) => h.removeAttribute("aria-sort"));
        th.setAttribute("aria-sort", dir);
        const sign = dir === "ascending" ? 1 : -1;

        const cellKey = (tr) => {
          const cell = tr.children[colIndex];
          if (!cell) return "";
          const raw = cell.dataset.sort;
          return raw !== undefined ? raw : cell.textContent.trim();
        };

        const rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
        rows.sort((a, b) => {
          const ka = cellKey(a);
          const kb = cellKey(b);
          const ea = ka === "" || ka == null;
          const eb = kb === "" || kb == null;
          if (ea && eb) return 0;
          if (ea) return 1;   // empties always last, regardless of direction
          if (eb) return -1;
          if (isNum) return (parseFloat(ka) - parseFloat(kb)) * sign;
          return ka.localeCompare(kb) * sign;
        });
        rows.forEach((tr) => tbody.appendChild(tr));
      }

      heads.forEach((th, colIndex) => {
        th.addEventListener("click", () => sortBy(th, colIndex));
        th.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            sortBy(th, colIndex);
          }
        });
      });
    });
  }
  makeVariantTablesSortable();

  // SAE table expanders: each button toggles the `collapsed` class on its
  // .sae-table-block (CSS hides rows 11+ when collapsed) and swaps its label.
  function wireSaeExpanders(root) {
    (root || document).querySelectorAll(".sae-expand-btn").forEach((btn) => {
      const block = btn.closest(".sae-table-block");
      if (!block) return;
      const fullLabel = btn.textContent.trim();  // "Show all N"
      btn.addEventListener("click", () => {
        const collapsed = block.classList.toggle("collapsed");
        btn.setAttribute("aria-expanded", String(!collapsed));
        btn.textContent = collapsed ? fullLabel : "Show top 10";
      });
    });
  }
})();
