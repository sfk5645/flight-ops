// The menu at the top of every page (served at /web/nav.js). Self-contained: its own styles,
// light and dark, so each page keeps its own look underneath.
(() => {
  const pages = [["/", "Flight lookup"], ["/map", "Live map"], ["/alarms", "Alarms"], ["/status", "Status"]];
  const style = document.createElement("style");
  style.textContent = `
    .fo-nav { --fo-bg: #ffffff; --fo-text: #1d2330; --fo-muted: #5d6675; --fo-line: #dde1e7;
              --fo-accent: #2d5bd3; position: sticky; top: 0; z-index: 2000; height: 44px;
              display: flex; align-items: center; gap: 4px; padding: 0 16px; overflow-x: auto;
              background: var(--fo-bg); border-bottom: 1px solid var(--fo-line);
              font: 14px/1 system-ui, -apple-system, sans-serif; }
    @media (prefers-color-scheme: dark) {
      .fo-nav { --fo-bg: #1d2128; --fo-text: #e6e9ee; --fo-muted: #9aa3b2; --fo-line: #2e343d;
                --fo-accent: #7d9cf0; }
    }
    .fo-nav b { color: var(--fo-text); margin-right: 14px; white-space: nowrap; }
    .fo-nav a { color: var(--fo-muted); text-decoration: none; padding: 7px 10px; border-radius: 6px;
                white-space: nowrap; }
    .fo-nav a:hover { color: var(--fo-text); }
    .fo-nav a.on { color: var(--fo-accent); font-weight: 600; }`;
  document.head.append(style);
  const nav = document.createElement("nav");
  nav.className = "fo-nav";
  nav.innerHTML = "<b>✈ Flight Ops</b>" + pages.map(([href, name]) =>
    `<a href="${href}"${location.pathname === href ? ' class="on"' : ""}>${name}</a>`).join("");
  document.body.prepend(nav);
})();
