#pragma once
namespace aul {

const char* kIndexHtml =
R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aultra AI · lokálny agent</title>
<link rel="icon" href="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxMjggMTI4IiBmaWxsPSJub25lIj4KICA8ZGVmcz4KICAgIDxsaW5lYXJHcmFkaWVudCBpZD0iZzEiIHgxPSIxNiIgeTE9IjExMiIgeDI9IjExMiIgeTI9IjE2IiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+CiAgICAgIDxzdG9wIHN0b3AtY29sb3I9IiMxZDRlZDgiLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIuNTUiIHN0b3AtY29sb3I9IiMwODkxYjIiLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjMDg5MWIyIi8+CiAgICA8L2xpbmVhckdyYWRpZW50PgogICAgPGxpbmVhckdyYWRpZW50IGlkPSJnMiIgeDE9IjQwIiB5MT0iOTYiIHgyPSI5MiIgeTI9IjM2IiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+CiAgICAgIDxzdG9wIHN0b3AtY29sb3I9IiNmZmZmZmYiIHN0b3Atb3BhY2l0eT0iLjk4Ii8+CiAgICAgIDxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2ZmZmZmZiIgc3RvcC1vcGFjaXR5PSIuODIiLz4KICAgIDwvbGluZWFyR3JhZGllbnQ+CiAgPC9kZWZzPgogIDxyZWN0IHg9IjgiIHk9IjgiIHdpZHRoPSIxMTIiIGhlaWdodD0iMTEyIiByeD0iMzAiIGZpbGw9InVybCgjZzEpIi8+CiAgPHBhdGggZD0iTTY0IDMwIEw5MiA5NCBINzkgTDY0IDU3IEw0OSA5NCBIMzYgWiIgZmlsbD0idXJsKCNnMikiLz4KICA8cGF0aCBkPSJNNTQgNzggSDc0IiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1vcGFjaXR5PSIuNTUiIHN0cm9rZS13aWR0aD0iNiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIi8+CiAgPGNpcmNsZSBjeD0iMTAwIiBjeT0iMjgiIHI9IjciIGZpbGw9IiNmZmZmZmYiIGZpbGwtb3BhY2l0eT0iLjkiLz4KPC9zdmc+Cg==" type="image/svg+xml">
<style>
/* aultrai web — light theme. Tune the variables below. */
:root{
  --bg:#f5f4f0;
  --bg-2:#edf0f4;
  --panel:#ffffff;
  --panel-2:#f7f7f3;
  --ink:#18212b;
  --ink-2:#3c4956;
  --muted:#6f7a87;
  --line:#e4e2dc;
  --line-2:#d8d8d3;
  --accent:#17547d;
  --accent-2:#2a7ea8;
  --accent-ink:#ffffff;
  --danger:#c0392b;
  --ok:#1f8f5f;
  --bubble:#17547d;
  --radius:16px;
  --shadow:0 8px 24px rgba(24,40,55,.06), 0 1px 2px rgba(24,40,55,.05);
  --shadow-sm:0 1px 3px rgba(24,40,55,.06);
  --mono:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace;
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,"Times New Roman",serif;
  /* code blocks + syntax tokens (light) */
  --code-bg:#f7f9fc; --code-head:#eef2f9; --code-border:#dfe4ef;
  --code-ink:#26303d; --code-muted:#667085; --code-btn:#f3f5fa; --code-btn-hover:#e7ebf5;
  --tok-key:#cf222e; --tok-str:#0a3069; --tok-com:#6e7781; --tok-num:#0550ae;
  --tok-fn:#8250df; --tok-type:#953800; --tok-meta:#8250df; --tok-tag:#116329;
  --tok-attr:#0550ae; --tok-var:#953800; --tok-op:#57606a;
}
*{box-sizing:border-box}
html,body{height:100%}
@media (min-width:901px){
  html{zoom:.75}
}
body{
  margin:0;color:var(--ink);
  background:
    radial-gradient(1200px 520px at 50% -22%, #e6edf5 0%, transparent 68%),
    linear-gradient(180deg, var(--bg) 0%, var(--bg-2) 100%);
  font:15px/1.55 ui-sans-serif,system-ui,"Segoe UI",Roboto,"Segoe UI Emoji",sans-serif;
  display:flex;flex-direction:column;overflow:hidden;
}
#bg{position:fixed;inset:0;width:100%;height:100%;z-index:0;pointer-events:none}
body.no-anim #bg{display:none}
.app{position:relative;z-index:1}
body::after{display:none}
body::before{
  content:"";position:fixed;inset:-12%;z-index:0;pointer-events:none;
  background:
    radial-gradient(42% 36% at 18% 26%, rgba(42,126,168,.13), transparent 70%),
    radial-gradient(38% 32% at 82% 74%, rgba(23,84,125,.10), transparent 72%);
  animation:ambientDrift 26s ease-in-out infinite alternate;
}
@keyframes ambientDrift{
  from{transform:translate3d(-1%,0,0) scale(1)}
  to{transform:translate3d(1.6%,2%,0) scale(1.05)}
}
body.no-anim::before{display:none}

/* ---------------- top bar (one connected strip) ---------------- */
.appbar{
  flex:0 0 64px;display:flex;align-items:center;gap:11px;
  padding:0 18px;position:relative;z-index:5;color:#f2f7fa;
  background:linear-gradient(100deg,#103757 0%,#17547d 55%,#1b638e 100%);
  box-shadow:0 2px 12px rgba(16,55,87,.22);
}
.appbar::after{
  content:"";position:absolute;left:0;right:0;bottom:0;height:3px;pointer-events:none;
  background:linear-gradient(90deg,#c8102e 0%,#c8102e 88px,#eef4f9 88px,#eef4f9 148px,rgba(255,255,255,.16) 148px,rgba(255,255,255,.16) 100%);
}
.appbar .brand{display:flex;align-items:center;gap:10px;padding:0;text-decoration:none;color:#fff;flex:0 0 auto}
.appbar .logo{width:34px;height:34px;border-radius:10px;box-shadow:0 4px 12px rgba(0,0,0,.24)}
.appbar .wordmark{font-size:19px}
.appbar .wordmark .wm-a{
  font-size:26px;background:none;color:#fff;-webkit-text-fill-color:#fff;filter:none;
}
.appbar .wordmark .wm-ultra{color:#fff}
.appbar .wordmark .wm-ai{background:transparent;border:0;padding:0;color:#b9cddd;font-size:10px;letter-spacing:.16em}
.appbar .tag{display:none}
.appbar .fc-badge{
  margin:0;padding:3px 8px 3px 3px;font-size:8.5px;
  border-color:rgba(255,255,255,.2);background:rgba(255,255,255,.08);color:#dbe8f1;
}
.appbar .fc-badge:hover{background:rgba(255,255,255,.16);border-color:rgba(255,255,255,.35)}
.appbar .fc-badge .fc-mark{width:16px;height:16px;flex:0 0 16px;border-radius:5px;font-size:9px;background:#f2f7fa;color:#123c60;box-shadow:none}
.appbar-sep{width:1px;height:26px;background:rgba(255,255,255,.18);margin:0 3px;flex:0 0 auto}
.appbar .chip{background:rgba(255,255,255,.13);color:#eef5fa;max-width:34vw}
.appbar .chip.ghost{background:rgba(255,255,255,.07);color:#d7e4ee}
.appbar .chip.clickable:hover{background:rgba(255,255,255,.2)}
.appbar #modelName{
  background:transparent;border:0;border-radius:0;padding:0;
  max-width:38vw;color:#eaf3fa;font-weight:600;font-size:12.5px;
}
.appbar #ctxChip{
  background:transparent;border:0;border-radius:0;padding:0;
  color:#b9cddd;font-variant-numeric:tabular-nums;
}
.appbar #ctxChip::before{content:"·";margin:0 7px;opacity:.45}
.appbar #modelsBtn{
  display:inline-flex;align-items:center;gap:6px;
  border-radius:7px;padding:5px 11px;color:#dceaf4;
  background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.14);
}
.appbar #modelsBtn::before{
  content:"";width:13px;height:13px;flex:0 0 13px;background:currentColor;opacity:.85;
  -webkit-mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath fill='black' d='M8 1.5 1.5 5 8 8.5 14.5 5 8 1.5ZM2.6 7.2 8 10l5.4-2.8 1.1.6L8 11.4 1.5 7.8l1.1-.6Zm0 3.1L8 13.1l5.4-2.8 1.1.6L8 14.5 1.5 10.9l1.1-.6Z'/%3E%3C/svg%3E") center/contain no-repeat;
  mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath fill='black' d='M8 1.5 1.5 5 8 8.5 14.5 5 8 1.5ZM2.6 7.2 8 10l5.4-2.8 1.1.6L8 11.4 1.5 7.8l1.1-.6Zm0 3.1L8 13.1l5.4-2.8 1.1.6L8 14.5 1.5 10.9l1.1-.6Z'/%3E%3C/svg%3E") center/contain no-repeat;
}
.appbar #modelsBtn:hover{background:rgba(255,255,255,.13)}
.appbar #modelsBtn:hover::before{opacity:1}
.langswitch{
  display:inline-flex;align-items:center;gap:2px;padding:2px;flex:0 0 auto;
  border-radius:8px;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.12);
}
.langswitch button{
  display:inline-flex;align-items:center;gap:5px;border:0;cursor:pointer;
  background:transparent;color:#c6d8e5;border-radius:6px;padding:4px 7px;
  font:600 10.5px/1 ui-sans-serif,system-ui,"Segoe UI",sans-serif;letter-spacing:.04em;
}
.langswitch button:hover{background:rgba(255,255,255,.1);color:#fff}
.langswitch button.active{background:#eef4f9;color:#123c60}
.langswitch .flag{width:15px;height:10.5px;display:block;border-radius:1.5px;box-shadow:0 0 0 1px rgba(0,0,0,.1)}
.themeswitch svg{width:15px;height:15px;display:block}
.appbar .metrics{color:rgba(255,255,255,.7)}
.appbar .icon-btn{background:rgba(255,255,255,.1);color:#fff}
.appbar .icon-btn:hover{background:rgba(255,255,255,.2)}
.appbar .crumb{min-width:0}
.app{display:flex;flex:1;min-height:0;padding:14px 14px 8px;gap:14px}

/* ---------------- sidebar ---------------- */
.side{
  position:relative;
  width:286px;flex:0 0 286px;background:var(--panel);
  border:1px solid var(--line);border-radius:16px;
  box-shadow:var(--shadow-sm);
  display:flex;flex-direction:column;padding:16px;min-width:0;
  transition:width .18s ease,flex-basis .18s ease,padding .18s ease;
}
.side-body{display:flex;flex-direction:column;flex:1;min-height:0}
.side-toggle{
  position:absolute;top:50%;right:-9px;transform:translateY(-50%);
  width:18px;height:48px;padding:0;display:grid;place-items:center;cursor:pointer;
  border:1px solid var(--line);border-left:0;border-radius:0 8px 8px 0;
  background:var(--panel);color:var(--muted);z-index:4;
  box-shadow:2px 0 6px rgba(24,40,55,.05);
}
.side-toggle:hover{color:var(--accent);background:#fff}
.side-toggle .chev{font-size:14px;line-height:1;transition:transform .16s}
.side.collapsed .side-toggle .chev{transform:rotate(180deg)}
.side-rail{display:none;flex-direction:column;align-items:center;gap:8px;flex:1;min-height:0;padding:2px 0}
.side-rail .spacer{flex:1}
.side.collapsed{width:58px;flex:0 0 58px;padding:10px 6px}
.side.collapsed .side-body{display:none}
.side.collapsed .side-rail{display:flex}
.rail-btn{
  width:36px;height:36px;border-radius:9px;border:1px solid transparent;padding:0;
  display:grid;place-items:center;background:transparent;color:var(--ink-2);
  font-size:16px;cursor:pointer;
}
.rail-btn:hover{background:var(--panel-2);border-color:var(--line)}
.rail-btn.primary{
  background:var(--accent);color:#fff;font-size:21px;font-weight:600;
  box-shadow:0 4px 10px rgba(23,84,125,.2);
}
.rail-btn.primary:hover{background:#0f4468;border-color:transparent}
.rail-dot{width:9px;height:9px;border-radius:50%;background:var(--ok);margin:3px 0 4px}
.brand{display:flex;gap:12px;align-items:center;padding:4px 4px 16px}
.logo{width:42px;height:42px;border-radius:14px;box-shadow:0 8px 18px rgba(31,111,235,.28)}
.wordmark{display:flex;align-items:baseline;gap:1px;font-weight:850;letter-spacing:-.03em;font-size:20px;line-height:1}
.wordmark .wm-a{
  font-size:27px;font-weight:900;letter-spacing:-.04em;line-height:.9;
  background:linear-gradient(135deg,#1d4ed8 0%,#0891b2 55%,#0891b2 120%);
  -webkit-background-clip:text;background-clip:text;color:transparent;
  filter:drop-shadow(0 4px 10px rgba(31,111,235,.25));
}
.wordmark .wm-ultra{color:var(--ink);font-weight:750;letter-spacing:-.02em}
.wordmark .wm-ai{
  margin-left:4px;font-size:10.5px;font-weight:800;letter-spacing:.16em;
  color:#1f6feb;align-self:center;padding:2px 6px;border-radius:6px;
  background:#eaf2ff;border:1px solid #d3e3ff;
}
.tag{font-size:10px;color:var(--muted);letter-spacing:.24em;text-transform:uppercase;margin-top:4px}
.new{
  display:flex;align-items:center;justify-content:center;gap:8px;
  width:100%;padding:11px 14px;border:0;border-radius:12px;cursor:pointer;
  color:#fff;font-weight:700;font-size:14px;
  background:var(--accent);
  box-shadow:0 4px 12px rgba(23,84,125,.22);
  transition:transform .12s ease, box-shadow .12s ease, background .12s ease;
}
.new:hover{background:#0f4468;transform:translateY(-1px);box-shadow:0 8px 18px rgba(23,84,125,.26)}
.new .plus{font-size:18px;line-height:1}
.search-wrap{margin-top:12px}
.search{
  width:100%;box-sizing:border-box;padding:9px 12px;border-radius:12px;
  border:1px solid var(--line);background:rgba(255,255,255,.7);
  font:inherit;font-size:13px;color:var(--ink);outline:none;
  transition:border-color .12s,box-shadow .12s
}
.search::placeholder{color:var(--muted)}
.search:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(31,111,235,.12)}
.list{flex:1;overflow:auto;margin:10px -6px 0;padding:0 6px}
.group{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.09em;margin:12px 8px 6px}
.item{
  display:flex;align-items:center;gap:8px;padding:9px 10px;border-radius:12px;
  cursor:pointer;color:var(--ink-2);font-size:13.5px;margin-bottom:2px;transition:background .12s
}
.item:hover{background:#eef2f7}
.item.active{background:#e8f0fb;color:var(--ink);font-weight:600}
.item.pinned{background:rgba(31,111,235,.055)}
.item.pinned.active{background:#e8f0fb}
)HTML"
R"HTML(.item .t{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.item .pin{
  flex:0 0 18px;width:18px;height:18px;padding:0;border:0;background:none;
  color:var(--muted);opacity:.35;cursor:pointer;display:grid;place-items:center;
  transition:opacity .12s,color .12s,transform .12s
}
.item .pin svg{width:14px;height:14px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.item:hover .pin{opacity:.85}
.item .pin:hover{opacity:1;color:var(--accent)}
.item .pin.on{opacity:1;color:var(--accent);transform:rotate(-18deg)}
.item .del{
  flex:0 0 20px;width:20px;height:20px;margin-left:2px;padding:0;border:0;background:none;
  color:var(--muted);opacity:.45;cursor:pointer;font-size:16px;line-height:1;
  display:grid;place-items:center;border-radius:7px;
  transition:opacity .12s,color .12s,background .12s
}
.item:hover .del{opacity:.75}
.item .del:hover{opacity:1;color:var(--danger);background:rgba(239,91,107,.13)}
.item .del.armed{opacity:1;color:#fff;background:var(--danger)}
.list-empty{padding:16px 10px;text-align:center;font-size:12.5px;color:var(--muted)}
.side-foot{display:flex;align-items:center;gap:8px;padding:12px 6px 2px;border-top:1px solid var(--line);margin-top:8px}
.status-dot{width:8px;height:8px;border-radius:50%;background:var(--ok);box-shadow:0 0 0 3px rgba(23,178,106,.14)}
.status-dot.bad{background:var(--danger);box-shadow:0 0 0 3px rgba(239,91,107,.14)}
.side-model{flex:1;min-width:0;font-size:12px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;cursor:pointer}
.icon-btn{border:0;background:#eef2f7;color:var(--ink-2);width:30px;height:30px;border-radius:10px;cursor:pointer;font-size:15px}
.icon-btn:hover{background:#e3e9f2}
#menu{display:none}
@media (max-width:900px){#menu{display:inline-block}}

/* ---------------- main ---------------- */
.main{flex:1;min-width:0;display:flex;flex-direction:column;background:var(--panel);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow-sm);overflow:hidden}
.top{display:flex;align-items:center;gap:10px;padding:12px 18px;border-bottom:1px solid var(--line);background:rgba(255,255,255,.72);backdrop-filter:blur(10px)}
.crumb{display:flex;gap:8px;align-items:center;min-width:0}
.chip{font-size:12px;padding:5px 10px;border-radius:999px;background:#eaf2ff;color:#4b46b8;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:40vw}
.chip.ghost{background:#f4f7fb;color:var(--muted);font-weight:500}
#lang{flex:0 0 auto;min-width:46px;text-align:center;cursor:pointer;border:0}
#lang:hover{background:#e7e4ff}
.spacer{flex:1}
.metrics{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.side-api{display:flex;align-items:center;gap:7px;width:100%;min-width:0;margin-top:8px;padding:8px 10px;border:1px solid var(--line);border-radius:10px;background:transparent;color:var(--muted);font-family:ui-monospace,Consolas,monospace;font-size:11px;text-align:left;cursor:pointer}
.side-api:hover{background:rgba(127,127,127,.08);color:var(--ink-2)}
.side-api .api-tag{font-size:9px;font-weight:800;letter-spacing:.06em;opacity:.6}
.side-api .api-url{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.side-api .api-copy{opacity:.5;font-size:12px}

.chat{flex:1;overflow:auto;padding:26px 22px 10px;scroll-behavior:smooth}
.chat-inner{max-width:860px;margin:0 auto}
.turn{display:flex;gap:14px;margin:0 0 22px;align-items:flex-start}
.turn.user{flex-direction:row-reverse}
.avatar{width:32px;height:32px;flex:0 0 32px;border-radius:11px;display:grid;place-items:center;font-size:13px;font-weight:800;color:#fff;background:linear-gradient(135deg,#60a5fa,#1f6feb);box-shadow:var(--shadow-sm)}
.turn.user .avatar{background:linear-gradient(135deg,#1f6feb,#0891b2)}
.turn.assistant .avatar{background:linear-gradient(135deg,#0891b2,#1d4ed8)}
.bubble{max-width:min(680px,86%);min-width:0}
.turn.user .bubble{background:var(--bubble);color:#fff;border-radius:12px 12px 4px 12px;padding:11px 14px;box-shadow:0 4px 14px rgba(23,84,125,.16)}
.turn.assistant .bubble{background:var(--panel);border:1px solid var(--line);border-radius:12px 12px 12px 4px;padding:13px 16px;box-shadow:var(--shadow-sm)}
.bubble .body{white-space:pre-wrap;word-break:break-word}
.bubble .body p{margin:.35em 0}
.bubble .body h1,.bubble .body h2,.bubble .body h3{margin:.6em 0 .3em;font-size:1.05em}
.bubble .body code{font-family:var(--mono);font-size:.9em;background:#f1f2fa;border:1px solid var(--line);border-radius:6px;padding:1px 5px}
.turn.user .bubble .body code{background:rgba(255,255,255,.18);border-color:rgba(255,255,255,.25)}
.bubble .body pre{background:#f7f9fc;border:1px solid var(--line);border-radius:12px;padding:12px 14px;overflow:auto;margin:.6em 0;white-space:pre;font:12.5px/1.55 var(--mono)}
.turn.user .bubble .body pre{background:rgba(255,255,255,.14);border-color:rgba(255,255,255,.22);color:#fff}

/* ---------------- fenced code blocks ---------------- */
.bubble .body .code-block{margin:.7em 0;border:1px solid var(--code-border);border-radius:12px;background:var(--code-bg);overflow:hidden;white-space:normal}
.bubble .body .code-head{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:6px 8px 6px 12px;background:var(--code-head);border-bottom:1px solid var(--code-border);font:600 11px/1.4 ui-sans-serif,system-ui,"Segoe UI",sans-serif;color:var(--code-muted);letter-spacing:.02em}
.code-head .code-lang{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.code-actions{display:flex;gap:6px;flex:0 0 auto}
.code-btn{border:1px solid var(--code-border);background:var(--code-btn);color:var(--code-muted);border-radius:7px;padding:3px 9px;min-width:62px;font:600 11px/1.5 inherit;cursor:pointer;transition:background .12s,color .12s,border-color .12s}
.code-btn svg{display:block}
.code-head .code-btn{display:inline-flex;align-items:center;justify-content:center;min-width:30px;padding:4px 7px}
.code-btn.pv{background:linear-gradient(135deg,var(--accent),#0891b2);color:#fff;border-color:transparent;box-shadow:0 2px 8px rgba(31,111,235,.25)}
.code-btn.pv:hover{color:#fff;filter:brightness(1.08)}
.code-btn.pv[aria-expanded="true"]{filter:brightness(1.15);box-shadow:0 0 0 2px rgba(31,111,235,.25)}
.code-btn:hover{color:var(--code-ink);border-color:var(--code-border);background:var(--code-btn-hover)}
.code-btn:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.code-btn.done{color:var(--ok);border-color:var(--ok)}
.bubble .body .code-block pre{margin:0;border:0;border-radius:0;background:transparent;color:var(--code-ink);padding:12px 14px;white-space:pre;overflow:auto;font:12.5px/1.55 var(--mono)}
.turn.user .bubble .body .code-block pre{background:transparent;border:0;color:var(--code-ink)}
.bubble .body .code-block code{background:none;border:0;border-radius:0;padding:0;font:inherit;color:inherit}
.bubble .body .code-preview{border-top:1px solid var(--code-border);background:#fff}
#previewPane{display:flex;flex-direction:column;flex:0 0 50%;max-width:50%;min-width:320px;border:1px solid var(--line);border-radius:16px;background:var(--panel);box-shadow:var(--shadow-sm);padding:8px;overflow:hidden}
#previewPane[hidden]{display:none}
#previewSplitter{flex:0 0 6px;cursor:col-resize;position:relative;align-self:stretch;touch-action:none}
#previewSplitter[hidden]{display:none}
#previewSplitter::before{content:"";position:absolute;top:8px;bottom:8px;left:2px;right:2px;border-radius:3px;background:var(--line);opacity:.65;transition:background .12s,opacity .12s}
#previewSplitter:hover::before,#previewSplitter.drag::before{background:var(--accent);opacity:1}
.preview-head{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:2px 4px 8px;font:600 12px/1.4 ui-sans-serif,system-ui,"Segoe UI",sans-serif;color:var(--muted)}
.preview-head .code-btn{min-width:auto}
#previewFrame{flex:1;width:100%;border:1px solid var(--line);border-radius:10px;background:#fff}
body.preview-open .chat{min-width:0}
body.preview-open .main{min-width:0}
@media (max-width:1100px){#previewPane{flex-basis:60%;max-width:60%}}
.turn.user .bubble .body .code-block code{background:none;border:0;color:inherit}
.tok-key{color:var(--tok-key)}
.tok-str{color:var(--tok-str)}
.tok-com{color:var(--tok-com);font-style:italic}
.tok-num{color:var(--tok-num)}
.tok-fn{color:var(--tok-fn)}
.tok-type{color:var(--tok-type)}
.tok-meta{color:var(--tok-meta)}
.tok-tag{color:var(--tok-tag)}
.tok-attr{color:var(--tok-attr)}
.tok-var{color:var(--tok-var)}
.tok-op{color:var(--tok-op)}
.bubble .body.stream-text{white-space:pre-wrap}

.think{margin:0 10px 0 0;border:1px solid var(--line);background:var(--panel-2);border-radius:12px;overflow:hidden;display:flex;flex-direction:row;max-width:50vw;min-width:60px}
.think summary{list-style:none;cursor:pointer;padding:8px 12px;font-size:12px;color:var(--muted);display:flex;align-items:center;gap:8px;user-select:none;flex:0 0 auto;white-space:nowrap}
.think summary::-webkit-details-marker{display:none}
.think summary::before{content:"▸";color:#a6abc4;transition:transform .15s}
.think[open] summary::before{transform:rotate(90deg)}
.think pre{margin:0;padding:0 14px 12px;white-space:pre-wrap;word-break:break-word;font:12.5px/1.55 var(--mono);color:#6f7488}
.think-body{padding:0 14px 12px;font-size:13px;line-height:1.55;color:#6f7488;overflow:auto;flex:1 1 auto;min-width:0}
.think-resize{width:6px;cursor:col-resize;background:var(--line);border-radius:0 12px 12px 0;touch-action:none;flex:0 0 auto}
.think-resize:hover{background:var(--accent)}
.think-body .code-block{margin:.5em 0}
body.dark .think-body{color:#9aa7b5}
.trace{margin:0 0 10px;border:1px solid var(--line);border-radius:12px;background:var(--panel-2);padding:8px 10px;font-size:12px;color:var(--muted)}
.trace summary{cursor:pointer;font-weight:600;color:var(--ink-2);font-size:12px}
.trace .t-row{margin:6px 0 0;padding-top:6px;border-top:1px dashed var(--line)}
.trace code{font-family:var(--mono);color:var(--accent);background:transparent;border:0;padding:0}
.trace .args{color:var(--ink-2);word-break:break-all}
.trace pre{margin:4px 0 0;padding:0;white-space:pre-wrap;font:11.5px/1.45 var(--mono);color:var(--muted);max-height:160px;overflow:auto;border:0;background:transparent}
.meta-line{margin-top:10px;font-size:11.5px;color:var(--ink-2);font-variant-numeric:tabular-nums;display:inline-flex;align-items:center;gap:8px;border:1px solid var(--line);border-radius:999px;padding:3px 12px;background:var(--panel-2);white-space:nowrap;max-width:100%;overflow:hidden;text-overflow:ellipsis}
.meta-line:empty{display:none}
.ws-note{margin-top:8px;font-size:12px;color:var(--muted)}
.ws-note[hidden]{display:none}
body.dark .meta-line{background:#0d131a;border-color:#1b222b}
.empty{height:100%;display:grid;place-items:center;text-align:center;color:var(--muted)}
.empty .big{font-family:var(--serif);font-size:30px;font-weight:600;color:var(--ink);letter-spacing:-.01em;margin-bottom:6px}
.empty .logo-lg{width:74px;height:74px;border-radius:22px;margin:0 auto 18px;box-shadow:0 18px 40px rgba(31,111,235,.25)}

/* ---------------- composer ---------------- */
.composer{padding:8px 20px 8px;background:linear-gradient(180deg,transparent,rgba(245,244,240,.92) 30%)}
.box{max-width:860px;margin:0 auto;background:var(--panel);border:1px solid var(--line);border-radius:18px;box-shadow:var(--shadow);padding:10px 10px 8px}
.box:focus-within{border-color:#9cc0ff;box-shadow:0 12px 30px rgba(31,111,235,.14)}
textarea{width:100%;border:0;outline:0;resize:none;background:transparent;color:var(--ink);font:15px/1.55 inherit;padding:8px 8px 4px;max-height:220px;min-height:28px}
.box-row{display:flex;align-items:center;gap:8px;padding:4px 4px 0}
.tool{border:0;background:#f2f3fb;color:var(--ink-2);border-radius:10px;padding:7px 10px;font-size:12.5px;cursor:pointer}
)HTML"
R"HTML(.tool:hover{background:#e9eaf8}
.tools-toggle{display:inline-flex;align-items:center;gap:6px}
.tools-toggle .dot{width:8px;height:8px;border-radius:50%;background:#b7bdd1;display:inline-block}
.tools-toggle.on .dot{background:#3a8f5a}
.tools-toggle[aria-pressed="false"]{opacity:.7;background:transparent}
body.dark .tool{background:#243041;color:#c9d6e5}
body.dark .tool:hover{background:#2c3b50}
body.dark .tools-toggle[aria-pressed="false"]{background:transparent}
.stop{border:0;background:#fff1f3;color:var(--danger);border-radius:10px;padding:8px 12px;font-weight:600;cursor:pointer}
.stop:disabled{opacity:.45;cursor:default}
.send{border:0;background:linear-gradient(135deg,var(--accent),#0891b2);color:#fff;border-radius:11px;padding:9px 15px;font-weight:700;cursor:pointer;box-shadow:0 8px 18px rgba(31,111,235,.25)}
.send:disabled{opacity:.5;cursor:default}
.send .arrow{margin-left:4px}
.hint{max-width:860px;margin:8px auto 0;font-size:11.5px;color:var(--muted);text-align:center;min-height:16px}
.attach-preview{display:none;max-width:860px;margin:0 auto 8px;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:8px 10px;gap:10px;align-items:center;box-shadow:var(--shadow-sm)}
.attach-preview img{max-height:54px;border-radius:9px;border:1px solid var(--line)}
.attach-preview .meta{display:flex;flex-direction:column;min-width:0;flex:1}
.attach-preview .meta b{font-size:12.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.attach-preview .meta span{font-size:11px;color:var(--muted)}
.attach-preview .x{border:0;background:#f2f3fb;border-radius:9px;width:28px;height:28px;cursor:pointer;color:var(--muted)}

/* ---------------- modal ---------------- */
.modal{position:fixed;inset:0;background:rgba(9,14,20,.35);backdrop-filter:blur(6px);display:none;place-items:center;z-index:20;padding:20px}
.modal.open{display:grid}
.sheet{width:min(560px,96vw);background:var(--panel);border-radius:22px;box-shadow:0 30px 80px rgba(9,14,20,.25);padding:22px}
.sheet-head{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-bottom:14px}
.sheet-head h2{margin:0;font-size:19px;letter-spacing:-.02em}
.sheet-head p{margin:4px 0 0;color:var(--muted);font-size:12.5px}
.field{display:flex;flex-direction:column;gap:6px;font-size:12px;color:var(--muted);margin-bottom:12px}
.field input,.field select{border:1px solid var(--line-2);border-radius:11px;padding:10px 12px;font:14px inherit;color:var(--ink);background:var(--panel-2)}
.field input:focus,.field select:focus{outline:0;border-color:#9cc0ff;box-shadow:0 0 0 3px rgba(31,111,235,.12)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:0 12px}
.switch{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--ink-2);margin:6px 0}
.switch em{color:var(--muted);font-style:normal;font-size:11.5px}
.tools-head{margin:14px 0 4px;padding-top:10px;border-top:1px solid var(--line);display:flex;flex-direction:column;gap:2px}
.tools-head b{font-size:13px}
.tools-head span{font-size:11.5px;color:var(--muted)}
.sheet-actions{display:flex;justify-content:flex-end;gap:10px;margin-top:16px}
.sheet-actions button{border:0;border-radius:11px;padding:10px 16px;font-weight:700;cursor:pointer;background:linear-gradient(135deg,var(--accent),#0891b2);color:#fff}
.sheet-actions .ghost{background:#f2f3fb;color:var(--ink-2)}

/* ---------------- models / connection ---------------- */
.chip.clickable{cursor:pointer}
.chip.clickable:hover{filter:brightness(1.06)}
.wide-btn{width:100%;margin:-2px 0 12px;border:1px solid var(--line-2);border-radius:11px;padding:10px 12px;background:var(--panel-2);color:var(--ink-2);font-weight:600;cursor:pointer}
.wide-btn:hover{border-color:var(--accent);color:var(--accent)}
.pick-btn{width:100%;border:0;border-radius:12px;padding:13px 16px;margin:4px 0 6px;background:var(--accent);color:#fff;font-weight:700;font-size:14px;cursor:pointer}
.pick-btn:hover{filter:brightness(1.05)}
.pick-btn:disabled{opacity:.55;cursor:default}
.adv-link{display:inline-block;margin:10px 0 4px;padding:0;border:0;background:none;color:var(--muted);font-size:12px;text-decoration:underline;cursor:pointer}
.adv-link:hover{color:var(--accent)}
.sheet.wide{width:min(860px,96vw);max-height:92vh;overflow:auto}
.models-dir-row{display:flex;gap:10px;align-items:flex-start}
.models-dir-row .grow{flex:1}
.models-dir-row .ghost{align-self:center;border:0;border-radius:11px;padding:10px 14px;background:var(--panel-2);color:var(--ink-2);font-weight:600;cursor:pointer}
.models-dir-row .ghost:hover{background:var(--line)}
.model-list{display:flex;flex-direction:column;gap:8px;max-height:38vh;overflow:auto;padding:6px;border:1px solid var(--line);border-radius:14px;background:var(--panel-2)}
.model-card{display:flex;align-items:center;gap:12px;width:100%;text-align:left;border:1px solid var(--line);background:var(--panel);border-radius:12px;padding:10px 12px;cursor:pointer;color:var(--ink);font:inherit}
.model-card:hover{border-color:var(--line-2)}
.model-card.selected{border-color:var(--accent);box-shadow:0 0 0 3px rgba(47,129,247,.14)}
.model-card .mc-main{flex:1;min-width:0}
.model-card .mc-name{font-weight:700;font-size:13.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.model-card .mc-meta{font-size:11.5px;color:var(--muted);margin-top:2px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.model-card .mc-reason{font-size:11px;color:var(--danger);margin-top:2px;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.model-suggest{display:flex;align-items:center;gap:12px;margin-top:10px;padding:10px 12px;border:1px dashed var(--line-2);border-radius:14px}
.model-suggest .mc-main{flex:1;min-width:0}
.model-suggest .mc-name{font-weight:700;font-size:13px}
.model-suggest .mc-meta{font-size:11.5px;color:var(--muted);margin-top:2px}
.model-suggest a{text-decoration:none;flex:none}
.badge{font-size:10.5px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;padding:3px 7px;border-radius:999px;background:var(--panel-2);color:var(--muted);white-space:nowrap}
.badge.ok{background:rgba(23,178,106,.14);color:var(--ok)}
.badge.bad{background:rgba(239,91,107,.14);color:var(--danger)}
.badge.active{background:rgba(47,129,247,.16);color:var(--accent)}
.muted-note{font-size:12px;color:var(--muted);padding:8px 2px 0;min-height:18px}
.loader{margin:14px 0 0;padding:12px 14px;border:1px solid var(--line);border-radius:14px;background:var(--panel-2)}
.loader[hidden]{display:none}
.loader-head{display:flex;justify-content:space-between;gap:12px;font-size:12.5px}
.loader-title{font-weight:700;color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.loader-time{color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
.loader-bar{height:8px;margin:9px 0 6px;border-radius:999px;background:var(--line);overflow:hidden}
.loader-bar i{display:block;width:36%;height:100%;border-radius:999px;background:linear-gradient(90deg,var(--accent),var(--accent-2));animation:loadslide 1.15s ease-in-out infinite}
@keyframes loadslide{0%{transform:translateX(-110%)}100%{transform:translateX(320%)}}
.loader-phase{font-size:11.5px;color:var(--muted)}
.load-banner{display:flex;align-items:center;gap:12px;margin:10px 18px 0;padding:10px 14px;border:1px solid var(--line);border-radius:14px;background:var(--panel-2)}
.load-banner[hidden]{display:none}
.load-strip{display:flex;align-items:center;gap:10px;margin:0 0 8px;padding:9px 12px;border:1px solid var(--line);border-radius:12px;background:var(--panel-2);min-height:46px;box-sizing:border-box}
.load-strip[hidden]{display:none}
.ls-spinner{width:16px;height:16px;flex:none;border:2px solid var(--line-2);border-top-color:var(--accent);border-radius:50%;animation:aulSpin .8s linear infinite}
.ls-spinner[hidden]{display:none}
.ls-body{flex:1;min-width:0}
.ls-text{font-size:13px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ls-sub{font-size:11.5px;color:var(--muted);margin-top:1px}
.load-strip .ghost{border:0;border-radius:9px;padding:6px 11px;background:var(--line);color:var(--ink-2);cursor:pointer;flex:none}
@keyframes aulSpin{to{transform:rotate(360deg)}}
.lb-spin{width:18px;height:18px;border-radius:50%;border:2px solid var(--line-2);border-top-color:var(--accent);animation:spin .8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.lb-body{flex:1;min-width:0}
.lb-title{font-size:12.5px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lb-bar{height:5px;margin-top:6px;border-radius:999px;background:var(--line);overflow:hidden}
.lb-bar i{display:block;width:36%;height:100%;background:linear-gradient(90deg,var(--accent),var(--accent-2));animation:loadslide 1.15s ease-in-out infinite}
.conn{margin-top:16px;padding-top:4px;border-top:1px solid var(--line)}
.conn-grid{display:grid;grid-template-columns:1fr 1fr;gap:0 12px}
.copy-row{display:flex;gap:8px}
.copy-row input{flex:1;min-width:0}
.copy-row .copy{border:1px solid var(--line-2);border-radius:11px;padding:0 12px;background:var(--panel-2);color:var(--ink-2);font-weight:600;cursor:pointer;white-space:nowrap}
.copy-row .copy:hover{border-color:var(--accent);color:var(--accent)}
.snippet{margin-top:8px;border:1px solid var(--line);border-radius:12px;background:var(--panel-2);overflow:hidden}
.snippet summary{cursor:pointer;padding:9px 12px;font-size:12.5px;font-weight:600;color:var(--ink-2);user-select:none}
.snippet pre{margin:0;padding:0 12px 12px;overflow:auto;font:11.5px/1.55 var(--mono);color:var(--ink-2);white-space:pre-wrap}
.toast{position:fixed;left:50%;bottom:24px;transform:translateX(-50%) translateY(20px);opacity:0;pointer-events:none;z-index:40;max-width:min(560px,92vw);padding:10px 16px;border-radius:12px;background:var(--ink);color:var(--bg);font-size:13px;font-weight:600;box-shadow:var(--shadow);transition:opacity .18s,transform .18s}
.toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
@media (max-width:700px){.conn-grid{grid-template-columns:1fr}.models-dir-row{flex-wrap:wrap}.models-dir-row .ghost{width:100%}}

@media (max-width:900px){
  .app{padding:8px;gap:8px}
  .appbar{padding:0 10px;gap:8px}
  .appbar .fc-badge,.appbar-sep,.appbar .metrics{display:none}
  .appbar .chip{max-width:26vw}
  .side{position:fixed;left:8px;top:64px;bottom:8px;z-index:10;transform:translateX(-110%);transition:transform .2s}
  .side.open{transform:none}
  .side.collapsed{width:286px;flex-basis:286px;padding:16px}
  .side.collapsed .side-body{display:flex}
  .side.collapsed .side-rail{display:none}
  .side-toggle{display:none}
  .bubble{max-width:92%}
}

/* ---------------- dark (optional) ---------------- */
body.dark{
  --bg:#0a0d12; --bg-2:#0d1117; --panel:#11161d; --panel-2:#0d131a;
  --ink:#e6edf3; --ink-2:#c2ccd6; --muted:#8b949e;
  --line:#21262d; --line-2:#30363d; --accent:#2f81f7; --accent-2:#39d2c0;
  --bubble:#1f6feb;
  --shadow:0 12px 32px rgba(0,0,0,.45), 0 2px 8px rgba(0,0,0,.3);
  --shadow-sm:0 2px 8px rgba(0,0,0,.35);
  --code-bg:#0b0f14; --code-head:#111821; --code-border:#21262d;
  --code-ink:#d6dee8; --code-muted:#8b949e; --code-btn:#161b22; --code-btn-hover:#1f2731;
  --tok-key:#ff7b72; --tok-str:#a5d6ff; --tok-com:#8b949e; --tok-num:#79c0ff;
  --tok-fn:#d2a8ff; --tok-type:#ffa657; --tok-meta:#d2a8ff; --tok-tag:#7ee787;
  --tok-attr:#79c0ff; --tok-var:#ffa657; --tok-op:#c9d1d9;
  color:var(--ink);
  background:
    radial-gradient(1100px 600px at 8% -10%, rgba(47,129,247,.16) 0%, transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(57,210,192,.10) 0%, transparent 55%),
    linear-gradient(180deg,#0a0d12 0%,#0d1117 100%);
}
body.dark::before{opacity:.22}
body.dark::after{opacity:.18}
body.dark .side,body.dark .main{background:rgba(17,22,29,.86);border-color:#1b222b}
body.dark .top{background:rgba(13,17,23,.9);border-color:#1b222b}
body.dark .composer{background:linear-gradient(180deg,transparent,rgba(13,17,23,.92) 32%)}
)HTML"
R"HTML(body.dark .box{background:#11161d;border-color:#21262d}
body.dark .box:focus-within{border-color:#2f81f7;box-shadow:0 12px 30px rgba(47,129,247,.18)}
body.dark .turn.assistant .bubble{background:#11161d;border-color:#21262d}
body.dark .item:hover{background:#151c25}
body.dark .item.active{background:#1b2531;color:#fff}
body.dark .item.pinned{background:rgba(47,129,247,.10)}
body.dark .item.pinned.active{background:#1b2531}
body.dark .search{background:#0e141b;border-color:#222b36;color:#e6edf3}
body.dark .search::placeholder{color:#7d8794}
body.dark .search:focus{border-color:#2f81f7;box-shadow:0 0 0 3px rgba(47,129,247,.16)}
body.dark .list-empty{color:#7d8794}
body.dark .chip{background:#12233d;color:#79b8ff}
body.dark .chip.ghost{background:#161b22;color:#8b949e}
body.dark .tool{background:#161b22;color:#c2ccd6}
body.dark .tool:hover,body.dark .icon-btn:hover{background:#1f2731}
body.dark .icon-btn{background:#161b22;color:#c2ccd6}
body.dark .stop{background:#2a1215;color:#ff7b72}
body.dark .attach-preview{background:#11161d;border-color:#21262d}
body.dark .attach-preview .x{background:#161b22;color:#8b949e}
body.dark .bubble .body pre{background:#0b0f14;border-color:#21262d;color:#d6dee8}
body.dark .bubble .body code{background:#161b22;border-color:#21262d;color:#e6edf3}
body.dark .think{background:#0d131a;border-color:#1b222b}
body.dark .think pre{color:#9aa7b5}
body.dark .sheet{background:#0f151c}
body.dark .field input,body.dark .field select{background:#0b0f14;border-color:#21262d;color:#e6edf3}
body.dark .sheet-actions .ghost{background:#161b22;color:#c2ccd6}
body.dark .modal{background:rgba(0,0,0,.55)}
body.dark .wordmark .wm-a{filter:drop-shadow(0 4px 12px rgba(47,129,247,.35))}
body.dark .wordmark .wm-ai{background:#12233d;border-color:#1d3a5f;color:#79b8ff}
body.dark .tag{color:#6e7b8b}

/* ---------------- FORCECODE branding ---------------- */
.fc-mark{
  width:26px;height:26px;flex:0 0 26px;border-radius:8px;display:grid;place-items:center;
  color:#fff;font-weight:900;font-size:14px;
  background:linear-gradient(135deg,#1d4ed8,#0891b2);
  box-shadow:0 6px 14px rgba(29,78,216,.35);
}
.fc-badge{
  display:inline-flex;align-items:center;gap:6px;margin-top:6px;padding:4px 10px 4px 4px;
  border:1px solid var(--line);border-radius:999px;text-decoration:none;
  font-size:9px;font-weight:800;letter-spacing:.14em;color:var(--ink-2);
  background:rgba(47,129,247,.08);transition:border-color .16s,background .16s;
  width:max-content;
}
.fc-badge:hover{border-color:rgba(47,129,247,.55);background:rgba(47,129,247,.16)}
.fc-badge .fc-mark{width:18px;height:18px;flex:0 0 18px;border-radius:5px;font-size:10px;box-shadow:none}
body.dark .fc-badge{background:rgba(47,129,247,.12);border-color:#21262d}

.empty-brand{
  display:inline-flex;align-items:center;gap:8px;margin-top:20px;padding:7px 13px 7px 8px;
  border:1px solid var(--line);border-radius:999px;text-decoration:none;
  font-size:11px;font-weight:800;letter-spacing:.16em;color:var(--muted);
  background:rgba(47,129,247,.07);transition:border-color .16s,color .16s,transform .16s;
}
.empty-brand:hover{border-color:rgba(47,129,247,.55);color:var(--ink-2);transform:translateY(-1px)}
.empty-brand .fc-mark{width:20px;height:20px;flex:0 0 20px;border-radius:6px;font-size:11px;box-shadow:none}
.empty-brand em{font-style:normal;font-weight:500;letter-spacing:0;text-transform:none;color:var(--muted)}
body.dark .empty-brand{background:rgba(47,129,247,.12);border-color:#21262d}

.build-stamp{margin:14px 0 2px;font-size:11px;color:var(--muted);text-align:right;font-variant-numeric:tabular-nums;letter-spacing:.02em;opacity:.85}

/* ---------------- scrollbars ---------------- */
*{scrollbar-width:thin;scrollbar-color:#2a3644 transparent}
*::-webkit-scrollbar{width:10px;height:10px}
*::-webkit-scrollbar-track{background:transparent}
*::-webkit-scrollbar-thumb{background:#26313d;border-radius:8px;border:2px solid transparent;background-clip:padding-box}
*::-webkit-scrollbar-thumb:hover{background:#35465a;background-clip:padding-box}
*::-webkit-scrollbar-corner{background:transparent}
body:not(.dark){scrollbar-color:#c3ccd8 transparent}
body:not(.dark) *::-webkit-scrollbar-thumb{background:#ccd4df;border:2px solid transparent;background-clip:padding-box}
body:not(.dark) *::-webkit-scrollbar-thumb:hover{background:#b7c2d0;background-clip:padding-box}
.trace pre::-webkit-scrollbar{width:8px;height:8px}
.trace pre::-webkit-scrollbar-thumb{background:#2f3d4d;border:2px solid transparent;background-clip:padding-box}

.trace:empty{display:none}
.think:empty{display:none}

/* typing cursor while streaming */
.turn.streaming .bubble .body::after{content:"▍";color:var(--accent);animation:aulBlink 1s steps(1) infinite}
/* three-dot "waiting for first token" indicator */
.typing{display:inline-flex;gap:5px;align-items:center;padding:4px 2px 2px}
.typing[hidden]{display:none}
.typing i{width:6px;height:6px;border-radius:50%;background:var(--muted);animation:aulDots 1.2s infinite ease-in-out}
.typing i:nth-child(2){animation-delay:.15s}
.typing i:nth-child(3){animation-delay:.3s}
@keyframes aulDots{0%,80%,100%{opacity:.25;transform:translateY(0)}40%{opacity:1;transform:translateY(-2px)}}
.chat-error{display:flex;align-items:center;gap:10px;margin:8px 0 2px;padding:8px 10px;border:1px solid #e6b4b4;border-radius:10px;background:#fff3f3;color:#a33;font-size:12.5px}
.chat-error[hidden]{display:none}
.chat-error .retry{border:0;border-radius:8px;padding:5px 10px;background:#a33;color:#fff;font-weight:700;cursor:pointer}
body.model-loading .composer{opacity:.55;pointer-events:none}
body.dark .chat-error{background:#2a1618;border-color:#5a2a2e;color:#ffb3b3}
@keyframes aulBlink{50%{opacity:0}}

/* ---------------- attachments / context bar / drop overlay ---------------- */
.attach-preview{display:none;flex-wrap:wrap;gap:8px;margin-bottom:8px}
.attach-chip{display:flex;align-items:center;gap:8px;border:1px solid var(--line);background:var(--panel-2);border-radius:10px;padding:4px 6px 4px 4px;font-size:12px;max-width:280px}
.attach-chip img{width:34px;height:34px;object-fit:cover;border-radius:7px}
.attach-chip .doc{width:34px;height:34px;border-radius:7px;background:linear-gradient(135deg,#1f6feb,#0891b2);opacity:.75}
.attach-chip .nm{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.attach-chip .x{border:0;background:transparent;color:var(--muted);cursor:pointer;font-size:15px;padding:0 2px}
.attach-chip .x:hover{color:#ef4444}
.ctxbar{display:none;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;border:1px solid #7a5c15;background:rgba(250,204,21,.08);border-radius:12px;padding:8px 12px;font-size:12.5px;color:var(--ink-2)}
.ctxbar .ctxmsg{flex:1 1 auto}
.drop-overlay{position:fixed;inset:0;display:none;place-items:center;background:rgba(8,12,18,.72);z-index:60;backdrop-filter:blur(2px)}
.drop-overlay.on{display:grid}
.drop-overlay .dov-inner{border:2px dashed var(--accent);border-radius:20px;padding:36px 56px;font-size:18px;font-weight:700;text-align:center;color:var(--ink);line-height:1.5}
.drop-overlay .dov-inner span{font-size:12.5px;font-weight:400;color:var(--muted)}

/* thumbnails inside a user message */
.msg-attach{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px}
.msg-attach img{max-width:200px;max-height:200px;border-radius:10px;border:1px solid rgba(255,255,255,.22);display:block}
.msg-attach .file{font-size:11.5px;padding:2px 8px;border-radius:8px;background:rgba(255,255,255,.16)}

/* subtle global footer */
.appfoot{
  flex:0 0 auto;display:flex;justify-content:center;align-items:center;gap:6px;
  padding:0 0 6px;font-size:11px;color:var(--muted);letter-spacing:.02em;
  animation:footIn .55s ease both;
}
@keyframes footIn{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:none}}
.appfoot .fc-powered{
  position:relative;overflow:hidden;border-radius:4px;padding:1px 3px;margin:-1px -3px;
  display:inline-flex;align-items:center;gap:6px;text-decoration:none;color:var(--muted);
}
.appfoot .fc-powered::after{
  content:"";position:absolute;top:-30%;bottom:-30%;width:38%;pointer-events:none;
  background:linear-gradient(100deg,transparent,rgba(208,232,248,.95),transparent);
  transform:translateX(-180%);mix-blend-mode:screen;
  animation:brandSweep 8.5s ease-in-out infinite;
}
@keyframes brandSweep{
  0%,58%{transform:translateX(-180%)}
  82%,100%{transform:translateX(330%)}
}
.appfoot .fc-powered:hover{color:var(--accent)}
.appfoot .fc-logo{
  height:12px;width:auto;display:block;filter:invert(1);opacity:.7;
  transition:opacity .18s,transform .18s;
  animation:fcBreath 7s ease-in-out infinite;
}
@keyframes fcBreath{0%,100%{opacity:.64}50%{opacity:.84}}
.appfoot .fc-powered:hover .fc-logo{opacity:1;transform:translateY(-1px);animation:none}
.appfoot .fc-url{font-size:11px;font-weight:500;letter-spacing:0}
.appfoot .dot{opacity:.45;font-weight:400}
body.dark .appfoot .fc-logo{filter:none;opacity:.8}
body.no-anim .appfoot,
body.no-anim .appfoot .fc-logo,
body.no-anim .appfoot .fc-powered::after{animation:none}

/* context slider (Models modal) */
input[type="range"] { width: 100%; accent-color: #38bdf8; height: 22px; }
.ctx-row { align-items: center; }
.ctx-note { max-width: 240px; }

/* corner brand on the empty screen: out of the centered content, subtle */
.empty-brand.corner{
  position:fixed; right:16px; bottom:104px; margin:0; z-index:4;
  padding:5px 10px 5px 6px; font-size:10px; letter-spacing:.14em;
  opacity:.72; background:transparent; border-color:transparent;
}
.empty-brand.corner:hover{opacity:1; border-color:var(--line); background:rgba(47,129,247,.07); transform:none}
.empty-brand.corner em{display:none}
.empty-brand.corner .fc-mark{width:16px;height:16px;flex:0 0 16px;border-radius:5px;font-size:9px}
body.dark .empty-brand.corner{background:transparent;border-color:transparent}
body.dark .empty-brand.corner:hover{background:rgba(47,129,247,.10);border-color:#21262d}

.ctx-apply{margin-left:6px;flex:0 0 auto;font-size:12px;padding:6px 12px}

/* ---------------- HW X-Ray pane (half of the chat column, hideable) ---------------- */
.hw-pane{flex:0 0 auto;display:flex;flex-direction:column;min-height:120px;height:50%;border-bottom:1px solid var(--line);background:#05070b}
.hw-pane[hidden]{display:none}
.hw-bar{display:flex;align-items:center;gap:8px;padding:6px 12px;border-bottom:1px solid var(--line);background:var(--panel-2);flex:0 0 auto}
.hw-title{font:600 12px/1.3 ui-sans-serif,system-ui,"Segoe UI",sans-serif;color:var(--ink)}
.hw-sub{font:10.5px var(--mono);color:var(--muted)}
.hw-bar .chip{padding:2px 8px;font-size:12px}
.hw-device{max-width:220px;border:1px solid var(--line-2);border-radius:8px;background:var(--panel);color:var(--ink-2);font:11px ui-sans-serif,system-ui,"Segoe UI",sans-serif;padding:3px 6px;outline:none;cursor:pointer}
.hw-device:hover{border-color:var(--accent);color:var(--accent)}
.hw-pane iframe{flex:1;width:100%;min-height:0;border:0;background:#000}
.hw-splitter{flex:0 0 6px;cursor:row-resize;position:relative;touch-action:none}
.hw-splitter[hidden]{display:none}
.hw-splitter::before{content:"";position:absolute;left:8px;right:8px;top:2px;bottom:2px;border-radius:3px;background:var(--line);opacity:.65;transition:background .12s,opacity .12s}
.hw-splitter:hover::before,.hw-splitter.drag::before{background:var(--accent);opacity:1}
body.hw-resizing{cursor:row-resize;user-select:none}

/* ---------------- app bar tool icons ---------------- */
.appbar .appbar-tool{background:rgba(255,255,255,.07);color:#d7e4ee;flex:0 0 auto}
.appbar .appbar-tool:hover{background:rgba(255,255,255,.17)}
.appbar .appbar-tool[aria-pressed="true"]{background:rgba(255,255,255,.28);box-shadow:inset 0 0 0 1px rgba(255,255,255,.38)}
.appbar .appbar-tool:disabled{opacity:.38;pointer-events:none}

/* ---------------- right workspace pane ---------------- */
.ws-splitter{flex:0 0 6px;cursor:col-resize;position:relative;align-self:stretch;touch-action:none}
)HTML"
R"HTML(.ws-splitter[hidden]{display:none}
.ws-splitter::before{content:"";position:absolute;top:8px;bottom:8px;left:2px;right:2px;border-radius:3px;background:var(--line);opacity:.65;transition:background .12s,opacity .12s}
.ws-splitter:hover::before,.ws-splitter.drag::before{background:var(--accent);opacity:1}
.ws-pane{flex:0 0 340px;min-width:280px;max-width:620px;display:flex;flex-direction:column;min-height:0;background:var(--panel);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow-sm);overflow:hidden}
.ws-pane[hidden]{display:none}
.ws-head{display:flex;align-items:center;gap:8px;padding:10px 12px 5px}
.ws-head-main{min-width:0;flex:1;display:flex;flex-direction:column}
.ws-title{font:600 13px/1.3 ui-sans-serif,system-ui,"Segoe UI",sans-serif;color:var(--ink)}
.ws-folder{font:11px/1.45 var(--mono);color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ws-head-actions{display:flex;gap:4px}
.ws-actions{display:flex;gap:4px;padding:0 10px 8px;flex-wrap:wrap}
.ws-btn{border:1px solid var(--line-2);border-radius:8px;background:var(--panel-2);color:var(--ink-2);font-weight:600;font-size:11px;padding:4px 8px;cursor:pointer;text-decoration:none;white-space:nowrap}
.ws-btn:hover{border-color:var(--accent);color:var(--accent)}
.ws-small{font-size:10px;padding:3px 7px;margin-left:auto}
.ws-back{margin:6px 8px;display:inline-block}
.ws-tabs{display:flex;align-items:flex-end;gap:2px;padding:0 8px;overflow-x:auto;overflow-y:hidden;border-bottom:1px solid var(--line);scrollbar-width:thin;flex:0 0 auto}
.ws-tab{display:flex;align-items:center;gap:6px;flex:0 0 auto;max-width:170px;padding:6px 8px 5px;border:1px solid transparent;border-bottom:0;border-radius:8px 8px 0 0;color:var(--muted);font-size:11.5px;cursor:pointer}
.ws-tab.active{background:var(--panel);border-color:var(--line);color:var(--ink);margin-bottom:-1px;padding-bottom:6px;font-weight:600;box-shadow:inset 0 2px 0 var(--accent)}
.ws-tab-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ws-tab-x{border:0;background:transparent;color:inherit;opacity:.55;font-size:13px;line-height:1;cursor:pointer;padding:0 1px}
.ws-tab-x:hover{opacity:1;color:var(--danger)}
.ws-tab-add{border:0;background:transparent;color:var(--muted);font-size:16px;line-height:1;cursor:pointer;padding:2px 8px 5px;flex:0 0 auto}
.ws-tab-add:hover{color:var(--accent)}
.ws-filter{display:flex;align-items:center;gap:7px;margin:8px 10px;padding:6px 9px;border:1px solid var(--line-2);border-radius:9px;background:var(--panel-2);color:var(--muted);flex:0 0 auto}
.ws-filter input{flex:1;min-width:0;border:0;background:transparent;color:var(--ink);font:12px ui-sans-serif,system-ui,"Segoe UI",sans-serif;outline:none}
.ws-tree{flex:0 1 36%;min-height:74px;max-height:46%;overflow:auto;padding:0 6px 8px;border-bottom:1px solid var(--line)}
.ws-row{display:flex;align-items:center;gap:5px;padding:3px 6px;border-radius:6px;cursor:pointer;font-size:12px;color:var(--ink-2)}
.ws-row:hover{background:rgba(127,127,127,.09)}
.ws-row.dir{font-weight:600;color:var(--ink)}
.ws-chev{width:11px;flex:0 0 11px;color:var(--muted);font-size:10px;text-align:center}
.ws-glyph{width:16px;flex:0 0 16px;text-align:center;color:var(--accent);font:600 11px var(--mono)}
.ws-name{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ws-size{font-size:10.5px;color:var(--muted);font-variant-numeric:tabular-nums}
.ws-empty,.ws-error{padding:14px 10px;color:var(--muted);font-size:12px}
.ws-error{color:var(--danger)}
.ws-sub{color:var(--muted);font-size:11px;margin-top:4px}
.ws-preview{flex:1;min-height:0;display:flex;flex-direction:column;overflow:hidden}
.ws-pv-bar{display:flex;align-items:center;gap:6px;padding:6px 8px;border-bottom:1px solid var(--line);min-width:0;flex:0 0 auto}
.ws-pv-name{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font:11px var(--mono);color:var(--muted)}
.ws-trunc{font-size:10px;color:var(--muted);flex:0 0 auto}
.ws-frame{flex:1;width:100%;border:0;background:#fff;min-height:0}
.ws-img-wrap{flex:1;min-height:0;display:grid;place-items:center;overflow:auto;background:var(--panel-2);padding:8px}
.ws-img-wrap img{max-width:100%;max-height:100%}
.ws-code{flex:1;min-height:0;margin:0;padding:8px 0;overflow:auto;white-space:pre;background:var(--code-bg);color:var(--code-ink);font:11.5px/1.55 var(--mono);tab-size:2}
.ws-ln{display:inline-block;width:2.9em;margin-right:9px;padding-right:6px;text-align:right;color:var(--muted);border-right:1px solid var(--line);user-select:none}
body.ws-resizing{cursor:col-resize;user-select:none}
@media (max-width:1100px){
  .ws-pane{position:fixed;top:76px;right:14px;bottom:14px;width:min(360px,92vw);max-width:92vw;min-width:0;z-index:65;box-shadow:0 24px 60px rgba(9,14,20,.35)}
  .ws-splitter{display:none}
}

/* ---------------- scheduled tasks (schedules.js) ---------------- */
.sched-list{display:flex;flex-direction:column;gap:8px;margin:4px 0 8px;max-height:320px;overflow:auto}
.sched-item{border:1px solid var(--line);border-radius:12px;padding:10px 12px;background:var(--panel-2)}
.sched-item-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.sched-toggle{margin:0;flex:1 1 auto;min-width:160px}
.sched-name{font-weight:700;color:var(--ink)}
.sched-prompt{font-size:12.5px;color:var(--muted);margin:6px 0;white-space:pre-wrap;max-height:72px;overflow:hidden}
.sched-item-actions{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.sched-btn{border:0;border-radius:8px;padding:5px 9px;font-size:12px;background:var(--line);color:var(--ink-2);cursor:pointer}
.sched-btn:hover{background:var(--line-2)}
.sched-flags{margin-left:auto;padding:0;font-size:11px}
.sched-badge{font-size:11px;border-radius:999px;padding:2px 8px;background:var(--line);color:var(--muted)}
.sched-badge.ok{background:rgba(31,143,95,.12);color:var(--ok)}
.sched-badge.bad{background:rgba(192,57,43,.12);color:var(--danger)}
.sched-badge.running{background:rgba(23,84,125,.12);color:var(--accent)}
.sched-out{margin:8px 0 0;padding:8px;border-radius:8px;background:var(--panel);border:1px solid var(--line);max-height:220px;overflow:auto;font:11.5px/1.5 var(--mono);white-space:pre-wrap}
.sched-actions{display:flex;gap:8px;margin:6px 0 10px}
.sched-actions .ghost{border:0;border-radius:11px;padding:8px 14px;background:var(--panel-2);color:var(--ink-2);font-weight:600;cursor:pointer}
.sched-editor{border:1px solid var(--line);border-radius:14px;padding:12px;background:var(--panel-2);margin-bottom:8px}
.sched-editor .field textarea{border:1px solid var(--line-2);border-radius:11px;padding:10px 12px;font:14px inherit;color:var(--ink);background:var(--panel-2);resize:vertical}
.sched-editor #schedSave{border:0;border-radius:11px;padding:8px 16px;font-weight:700;cursor:pointer;background:linear-gradient(135deg,var(--accent),#0891b2);color:#fff}
.sched-row{display:flex;gap:10px;flex-wrap:wrap}
.sched-row .field{flex:1 1 140px}
.sched-days{display:flex;gap:4px;flex-wrap:wrap;padding-top:6px}
.sched-day{display:flex;align-items:center;gap:3px;font-size:11.5px;color:var(--ink-2);border:1px solid var(--line-2);border-radius:8px;padding:2px 6px;background:var(--panel)}
.bad-note{color:var(--danger)}
body.dark .sched-item,body.dark .sched-editor{background:#11161d;border-color:#21262d}
body.dark .sched-btn{background:#1f2731;color:#c2ccd6}
body.dark .sched-out{background:#0b0f14;border-color:#21262d;color:#d6dee8}
body.dark .sched-actions .ghost{background:#161b22;color:#c2ccd6}
body.dark .sched-editor .field textarea,body.dark .sched-day{background:#0b0f14;border-color:#21262d;color:#e6edf3}

</style>
</head>
<body class="no-anim">
<canvas id="bg" hidden></canvas>
<header class="appbar">
  <button id="menu" class="icon-btn" title="Konverzácie">☰</button>
  <div class="brand" aria-label="Aultra AI">
    <img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxMjggMTI4IiBmaWxsPSJub25lIj4KICA8ZGVmcz4KICAgIDxsaW5lYXJHcmFkaWVudCBpZD0iZzEiIHgxPSIxNiIgeTE9IjExMiIgeDI9IjExMiIgeTI9IjE2IiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+CiAgICAgIDxzdG9wIHN0b3AtY29sb3I9IiMxZDRlZDgiLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIuNTUiIHN0b3AtY29sb3I9IiMwODkxYjIiLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjMDg5MWIyIi8+CiAgICA8L2xpbmVhckdyYWRpZW50PgogICAgPGxpbmVhckdyYWRpZW50IGlkPSJnMiIgeDE9IjQwIiB5MT0iOTYiIHgyPSI5MiIgeTI9IjM2IiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+CiAgICAgIDxzdG9wIHN0b3AtY29sb3I9IiNmZmZmZmYiIHN0b3Atb3BhY2l0eT0iLjk4Ii8+CiAgICAgIDxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2ZmZmZmZiIgc3RvcC1vcGFjaXR5PSIuODIiLz4KICAgIDwvbGluZWFyR3JhZGllbnQ+CiAgPC9kZWZzPgogIDxyZWN0IHg9IjgiIHk9IjgiIHdpZHRoPSIxMTIiIGhlaWdodD0iMTEyIiByeD0iMzAiIGZpbGw9InVybCgjZzEpIi8+CiAgPHBhdGggZD0iTTY0IDMwIEw5MiA5NCBINzkgTDY0IDU3IEw0OSA5NCBIMzYgWiIgZmlsbD0idXJsKCNnMikiLz4KICA8cGF0aCBkPSJNNTQgNzggSDc0IiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1vcGFjaXR5PSIuNTUiIHN0cm9rZS13aWR0aD0iNiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIi8+CiAgPGNpcmNsZSBjeD0iMTAwIiBjeT0iMjgiIHI9IjciIGZpbGw9IiNmZmZmZmYiIGZpbGwtb3BhY2l0eT0iLjkiLz4KPC9zdmc+Cg==" alt="" class="logo">
    <span class="wordmark"><span class="wm-a">A</span><span class="wm-ultra">ultra</span><span class="wm-ai">AI</span></span>
  </div>
  <span class="appbar-sep"></span>
  <div class="crumb">
    <span class="chip clickable" id="modelName" title="Models">-</span>
    <span class="chip ghost" id="ctxChip">ctx -</span>
  </div>
  <button id="modelsBtn" class="chip ghost" data-i18n="modelsShort">Models</button>
  <button id="hwBtn" class="chip ghost" aria-pressed="false" title="HW X-Ray">HW</button>
  <div class="langswitch" id="lang" role="group" aria-label="Language">
    <button type="button" data-lang="en" title="English">
      <svg class="flag" viewBox="0 0 20 14" aria-hidden="true">
        <rect width="20" height="14" fill="#fff"/>
        <g fill="#b22234">
          <rect width="20" height="1.08" y="0"/><rect width="20" height="1.08" y="2.15"/>
          <rect width="20" height="1.08" y="4.31"/><rect width="20" height="1.08" y="6.46"/>
          <rect width="20" height="1.08" y="8.62"/><rect width="20" height="1.08" y="10.77"/>
          <rect width="20" height="1.08" y="12.92"/>
        </g>
        <rect width="8" height="7.54" fill="#3c3b6e"/>
        <g fill="#fff">
          <circle cx="1.6" cy="1.7" r=".38"/><circle cx="4" cy="1.7" r=".38"/><circle cx="6.4" cy="1.7" r=".38"/>
          <circle cx="2.8" cy="3.3" r=".38"/><circle cx="5.2" cy="3.3" r=".38"/>
          <circle cx="1.6" cy="4.9" r=".38"/><circle cx="4" cy="4.9" r=".38"/><circle cx="6.4" cy="4.9" r=".38"/>
          <circle cx="2.8" cy="6.4" r=".38"/><circle cx="5.2" cy="6.4" r=".38"/>
        </g>
      </svg>
      <span>EN</span>
    </button>
    <button type="button" data-lang="sk" title="Slovenčina">
      <svg class="flag" viewBox="0 0 20 14" aria-hidden="true">
        <rect width="20" height="14" fill="#fff"/>
        <rect width="20" height="4.67" y="4.67" fill="#0b4ea2"/>
        <rect width="20" height="4.66" y="9.34" fill="#ee1c25"/>
        <path d="M5.6 3.5h4.5v4.3c0 1.6-1.2 2.9-2.25 3.5-1.05-.6-2.25-1.9-2.25-3.5z" fill="#ee1c25" stroke="#fff" stroke-width=".55"/>
        <path d="M7.85 4.3v4.5M6.6 5.9h2.5M6.6 7.6h2.5" stroke="#fff" stroke-width=".5" stroke-linecap="round"/>
      </svg>
      <span>SK</span>
    </button>
  </div>
  <div class="langswitch themeswitch" id="theme" role="group" aria-label="Theme">
    <button type="button" data-theme="light" data-i18n-title="themeLight" data-i18n-aria="themeLight" title="Light theme" aria-label="Light theme">
      <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M18.7 5.3l-1.6 1.6M6.9 17.1l-1.6 1.6"/></svg>
    </button>
)HTML"
R"HTML(    <button type="button" data-theme="dark" data-i18n-title="themeDark" data-i18n-aria="themeDark" title="Dark theme" aria-label="Dark theme">
      <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20.5 14.2A8.6 8.6 0 0 1 9.8 3.5a8.6 8.6 0 1 0 10.7 10.7z"/></svg>
    </button>
    <button type="button" data-theme="auto" data-i18n-title="themeAuto" data-i18n-aria="themeAuto" title="Standard (system theme)" aria-label="Standard (system theme)">
      <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="M12 3.5v17a8.5 8.5 0 0 0 0-17z" fill="currentColor" stroke="none"/></svg>
    </button>
  </div>
  <div class="spacer"></div>
  <div class="metrics" id="metrics">—</div>
</header>
<div class="app">
  <aside class="side">
    <button id="sideToggle" class="side-toggle" title="Zbaliť panel" aria-label="Collapse sidebar"><span class="chev">‹</span></button>

    <div class="side-body">
      <button id="newchat" class="new">
        <span class="plus">+</span> Nová konverzácia
      </button>

      <div class="search-wrap">
        <input id="chatSearch" class="search" type="search" autocomplete="off" spellcheck="false">
      </div>

      <div class="list" id="chats"></div>

      <button id="apiChip" class="side-api" title="OpenAI-compatible base URL – click to copy">
        <span class="api-tag">API</span>
        <span class="api-url">…</span>
        <span class="api-copy">⧉</span>
      </button>

      <div class="side-foot">
        <div class="status-dot" id="dot"></div>
        <div class="side-model" id="sideModel">…</div>
        <button id="settings" class="icon-btn" title="Nastavenia">⚙</button>
      </div>
    </div>

    <div class="side-rail">
      <button class="rail-btn primary" id="railNew" title="Nová konverzácia">+</button>
      <button class="rail-btn" id="railSearch" title="Hľadať">
        <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><circle cx="7" cy="7" r="4.2" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M10.4 10.4L14 14" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
      </button>
      <div class="spacer"></div>
      <button class="rail-btn" id="railApi" title="Kopírovať API URL">⧉</button>
      <div class="rail-dot" id="railDot" title="Server status"></div>
      <button class="rail-btn" id="railSettings" title="Nastavenia">⚙</button>
    </div>
  </aside>

  <div class="main">
    <div class="load-banner" id="loadBanner" hidden>
      <div class="lb-spin"></div>
      <div class="lb-body">
        <div class="lb-title" id="loadBannerText">Loading model…</div>
        <div class="lb-bar"><i></i></div>
      </div>
    </div>

  <div class="hw-pane" id="hwPane" hidden>
    <div class="hw-bar">
      <span class="hw-title">HW X-Ray</span>
      <span class="hw-sub" id="hwSub">demo</span>
      <select id="hwDevice" class="hw-device" title="Device">
        <option value="um790_pro">Ryzen 9 7940HS + 780M</option>
        <option value="strix_halo">Ryzen AI Max+ 395 + 8060S</option>
        <option value="strix_point">Ryzen AI 9 HX 370 + 890M</option>
        <option value="ryzen_9950x3d">Ryzen 9 9950X3D</option>
        <option value="rx_9070xt">Radeon RX 9070 XT</option>
        <option value="rx_7900xtx">Radeon RX 7900 XTX</option>
      </select>
      <div class="spacer"></div>
      <button type="button" class="chip" id="hwReload" title="Reload">↻</button>
      <button type="button" class="chip" id="hwClose" title="Hide">×</button>
    </div>
    <iframe id="hwFrame" title="HW X-Ray" sandbox="allow-scripts allow-same-origin allow-forms"></iframe>
  </div>
  <div class="hw-splitter" id="hwSplitter" hidden></div>

  <main class="chat" id="chat"></main>

    <footer class="composer">
      <div class="ctxbar" id="ctxBar">
        <span class="ctxmsg" data-i18n="ctxNearLimit">Context is approaching the limit - what next?</span>
        <button class="chip" id="ctxGrow" data-i18n="ctxGrow">Increase context</button>
        <button class="chip" id="ctxCompact" data-i18n="ctxCompact">Compact context</button>
      </div>
      <div class="attach-preview" id="attachPreview"></div>
      <div class="load-strip" id="loadStrip" hidden aria-live="polite">
        <span class="ls-spinner" aria-hidden="true"></span>
        <div class="ls-body">
          <div class="ls-text" id="loadStripText">Loading model…</div>
          <div class="ls-sub" id="loadStripSub"></div>
        </div>
        <button class="ghost" id="loadStripRetry" hidden data-i18n="retry">Retry</button>
      </div>
      <div class="box">
        <textarea id="input" rows="1" placeholder="Napíš správu…   Enter = odoslať, Shift+Enter = nový riadok (Ctrl+V / drag&drop = príloha)"></textarea>
        <div class="box-row">
          <button class="tool" id="attach" title="Priložiť súbor">📎 Príloha</button>
          <button class="tool tools-toggle" id="toolsToggle" aria-pressed="true" data-i18n-title="toolsToggleTip" data-i18n-aria="toolsToggleTip" title="Send tool definitions with the request (off = shorter prompt, faster on big models)"><span class="dot"></span><span data-i18n="tools">Tools</span></button>
          <div class="spacer"></div>
          <button class="stop" id="stop" disabled>Stop</button>
          <button class="send" id="send">Poslať <span class="arrow">↗</span></button>
        </div>
      </div>
      <div class="hint" id="hint"></div>
    </footer>
  </div>
  <div id="previewSplitter" hidden></div>
  <aside id="previewPane" hidden>
    <div class="preview-head"><span>Preview</span><button type="button" class="code-btn" id="previewClose" title="Close" aria-label="Close preview"><svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg></button></div>
    <iframe id="previewFrame" sandbox="allow-scripts allow-forms allow-modals allow-popups" referrerpolicy="no-referrer" title="HTML preview"></iframe>
  </aside>
</div>

<footer class="appfoot">
  <span>Powered by</span>
  <a class="fc-powered" href="https://forcecode.sk" target="_blank" rel="noopener" aria-label="FORCECODE – forcecode.sk">
)HTML"
R"HTML(    <img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAMoAAAAbCAYAAAA9BxAiAAAACXBIWXMAABYlAAAWJQFJUiTwAAAKT2lDQ1BQaG90b3Nob3AgSUNDIHByb2ZpbGUAAHjanVNnVFPpFj333vRCS4iAlEtvUhUIIFJCi4AUkSYqIQkQSoghodkVUcERRUUEG8igiAOOjoCMFVEsDIoK2AfkIaKOg6OIisr74Xuja9a89+bN/rXXPues852zzwfACAyWSDNRNYAMqUIeEeCDx8TG4eQuQIEKJHAAEAizZCFz/SMBAPh+PDwrIsAHvgABeNMLCADATZvAMByH/w/qQplcAYCEAcB0kThLCIAUAEB6jkKmAEBGAYCdmCZTAKAEAGDLY2LjAFAtAGAnf+bTAICd+Jl7AQBblCEVAaCRACATZYhEAGg7AKzPVopFAFgwABRmS8Q5ANgtADBJV2ZIALC3AMDOEAuyAAgMADBRiIUpAAR7AGDIIyN4AISZABRG8lc88SuuEOcqAAB4mbI8uSQ5RYFbCC1xB1dXLh4ozkkXKxQ2YQJhmkAuwnmZGTKBNA/g88wAAKCRFRHgg/P9eM4Ors7ONo62Dl8t6r8G/yJiYuP+5c+rcEAAAOF0ftH+LC+zGoA7BoBt/qIl7gRoXgugdfeLZrIPQLUAoOnaV/Nw+H48PEWhkLnZ2eXk5NhKxEJbYcpXff5nwl/AV/1s+X48/Pf14L7iJIEyXYFHBPjgwsz0TKUcz5IJhGLc5o9H/LcL//wd0yLESWK5WCoU41EScY5EmozzMqUiiUKSKcUl0v9k4t8s+wM+3zUAsGo+AXuRLahdYwP2SycQWHTA4vcAAPK7b8HUKAgDgGiD4c93/+8//UegJQCAZkmScQAAXkQkLlTKsz/HCAAARKCBKrBBG/TBGCzABhzBBdzBC/xgNoRCJMTCQhBCCmSAHHJgKayCQiiGzbAdKmAv1EAdNMBRaIaTcA4uwlW4Dj1wD/phCJ7BKLyBCQRByAgTYSHaiAFiilgjjggXmYX4IcFIBBKLJCDJiBRRIkuRNUgxUopUIFVIHfI9cgI5h1xGupE7yAAygvyGvEcxlIGyUT3UDLVDuag3GoRGogvQZHQxmo8WoJvQcrQaPYw2oefQq2gP2o8+Q8cwwOgYBzPEbDAuxsNCsTgsCZNjy7EirAyrxhqwVqwDu4n1Y8+xdwQSgUXACTYEd0IgYR5BSFhMWE7YSKggHCQ0EdoJNwkDhFHCJyKTqEu0JroR+cQYYjIxh1hILCPWEo8TLxB7iEPENyQSiUMyJ7mQAkmxpFTSEtJG0m5SI+ksqZs0SBojk8naZGuyBzmULCAryIXkneTD5DPkG+Qh8lsKnWJAcaT4U+IoUspqShnlEOU05QZlmDJBVaOaUt2ooVQRNY9aQq2htlKvUYeoEzR1mjnNgxZJS6WtopXTGmgXaPdpr+h0uhHdlR5Ol9BX0svpR+iX6AP0dwwNhhWDx4hnKBmbGAcYZxl3GK+YTKYZ04sZx1QwNzHrmOeZD5lvVVgqtip8FZHKCpVKlSaVGyovVKmqpqreqgtV81XLVI+pXlN9rkZVM1PjqQnUlqtVqp1Q61MbU2epO6iHqmeob1Q/pH5Z/YkGWcNMw09DpFGgsV/jvMYgC2MZs3gsIWsNq4Z1gTXEJrHN2Xx2KruY/R27iz2qqaE5QzNKM1ezUvOUZj8H45hx+Jx0TgnnKKeX836K3hTvKeIpG6Y0TLkxZVxrqpaXllirSKtRq0frvTau7aedpr1Fu1n7gQ5Bx0onXCdHZ4/OBZ3nU9lT3acKpxZNPTr1ri6qa6UbobtEd79up+6Ynr5egJ5Mb6feeb3n+hx9L/1U/W36p/VHDFgGswwkBtsMzhg8xTVxbzwdL8fb8VFDXcNAQ6VhlWGX4YSRudE8o9VGjUYPjGnGXOMk423GbcajJgYmISZLTepN7ppSTbmmKaY7TDtMx83MzaLN1pk1mz0x1zLnm+eb15vft2BaeFostqi2uGVJsuRaplnutrxuhVo5WaVYVVpds0atna0l1rutu6cRp7lOk06rntZnw7Dxtsm2qbcZsOXYBtuutm22fWFnYhdnt8Wuw+6TvZN9un2N/T0HDYfZDqsdWh1+c7RyFDpWOt6azpzuP33F9JbpL2dYzxDP2DPjthPLKcRpnVOb00dnF2e5c4PziIuJS4LLLpc+Lpsbxt3IveRKdPVxXeF60vWdm7Obwu2o26/uNu5p7ofcn8w0nymeWTNz0MPIQ+BR5dE/C5+VMGvfrH5PQ0+BZ7XnIy9jL5FXrdewt6V3qvdh7xc+9j5yn+M+4zw33jLeWV/MN8C3yLfLT8Nvnl+F30N/I/9k/3r/0QCngCUBZwOJgUGBWwL7+Hp8Ib+OPzrbZfay2e1BjKC5QRVBj4KtguXBrSFoyOyQrSH355jOkc5pDoVQfujW0Adh5mGLw34MJ4WHhVeGP45wiFga0TGXNXfR3ENz30T6RJZE3ptnMU85ry1KNSo+qi5qPNo3ujS6P8YuZlnM1VidWElsSxw5LiquNm5svt/87fOH4p3iC+N7F5gvyF1weaHOwvSFpxapLhIsOpZATIhOOJTwQRAqqBaMJfITdyWOCnnCHcJnIi/RNtGI2ENcKh5O8kgqTXqS7JG8NXkkxTOlLOW5hCepkLxMDUzdmzqeFpp2IG0yPTq9MYOSkZBxQqohTZO2Z+pn5mZ2y6xlhbL+xW6Lty8elQfJa7OQrAVZLQq2QqboVFoo1yoHsmdlV2a/zYnKOZarnivN7cyzytuQN5zvn//tEsIS4ZK2pYZLVy0dWOa9rGo5sjxxedsK4xUFK4ZWBqw8uIq2Km3VT6vtV5eufr0mek1rgV7ByoLBtQFr6wtVCuWFfevc1+1dT1gvWd+1YfqGnRs+FYmKrhTbF5cVf9go3HjlG4dvyr+Z3JS0qavEuWTPZtJm6ebeLZ5bDpaql+aXDm4N2dq0Dd9WtO319kXbL5fNKNu7g7ZDuaO/PLi8ZafJzs07P1SkVPRU+lQ27tLdtWHX+G7R7ht7vPY07NXbW7z3/T7JvttVAVVN1WbVZftJ+7P3P66Jqun4lvttXa1ObXHtxwPSA/0HIw6217nU1R3SPVRSj9Yr60cOxx++/p3vdy0NNg1VjZzG4iNwRHnk6fcJ3/ceDTradox7rOEH0x92HWcdL2pCmvKaRptTmvtbYlu6T8w+0dbq3nr8R9sfD5w0PFl5SvNUyWna6YLTk2fyz4ydlZ19fi753GDborZ752PO32oPb++6EHTh0kX/i+c7vDvOXPK4dPKy2+UTV7hXmq86X23qdOo8/pPTT8e7nLuarrlca7nuer21e2b36RueN87d9L158Rb/1tWeOT3dvfN6b/fF9/XfFt1+cif9zsu72Xcn7q28T7xf9EDtQdlD3YfVP1v+3Njv3H9qwHeg89HcR/cGhYPP/pH1jw9DBY+Zj8uGDYbrnjg+OTniP3L96fynQ89kzyaeF/6i/suuFxYvfvjV69fO0ZjRoZfyl5O/bXyl/erA6xmv28bCxh6+yXgzMV70VvvtwXfcdx3vo98PT+R8IH8o/2j5sfVT0Kf7kxmTk/8EA5jz/GMzLdsAAESKaVRYdFhNTDpjb20uYWRvYmUueG1wAAAAAAA8P3hwYWNrZXQgYmVnaW49Iu+7vyIgaWQ9Ilc1TTBNcENlaGlIenJlU3pOVGN6a2M5ZCI/Pgo8eDp4bXBtZXRhIHhtbG5zOng9ImFkb2JlOm5zOm1ldGEvIiB4OnhtcHRrPSJBZG9iZSBYTVAgQ29yZSA1LjUtYzAxNCA3OS4xNTE0ODEsIDIwMTMvMDMvMTMtMTI6MDk6MTUgICAgICAgICI+CiAgIDxyZGY6UkRGIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgICAgIDxyZGY6RGVzY3JpcHRpb24gcmRmOmFib3V0PSIiCiAgICAgICAgICAgIHhtbG5zOnhtcD0iaHR0cDovL25zLmFkb2JlLmNvbS94YXAvMS4wLyIKICAgICAgICAgICAgeG1sbnM6ZGM9Imh0dHA6Ly9wdXJsLm9yZy9kYy9lbGVtZW50cy8xLjEvIgogICAgICAgICAgICB4bWxuczp4bXBNTT0iaHR0cDovL25zLmFkb2JlLmNvbS94YXAvMS4wL21tLyIKICAgICAgICAgICAgeG1sbnM6c3RFdnQ9Imh0dHA6Ly9ucy5hZG9iZS5jb20veGFwLzEuMC9zVHlwZS9SZXNvdXJjZUV2ZW50IyIKICAgICAgICAgICAgeG1sbnM6c3RSZWY9Imh0dHA6Ly9ucy5hZG9iZS5jb20veGFwLzEuMC9zVHlwZS9SZXNvdXJjZVJlZiMiCiAgICAgICAgICAgIHhtbG5zOnBob3Rvc2hvcD0iaHR0cDovL25zLmFkb2JlLmNvbS9waG90b3Nob3AvMS4wLyIKICAgICAgICAgICAgeG1sbnM6dGlmZj0iaHR0cDovL25zLmFkb2JlLmNvbS90aWZmLzEuMC8iCiAgICAgICAgICAgIHhtbG5zOmV4aWY9Imh0dHA6Ly9ucy5hZG9iZS5jb20vZXhpZi8xLjAvIj4KICAgICAgICAgPHhtcDpDcmVhdG9yVG9vbD5BZG9iZSBQaG90b3Nob3AgQ0MgKE1hY2ludG9zaCk8L3htcDpDcmVhdG9yVG9vbD4KICAgICAgICAgPHhtcDpDcmVhdGVEYXRlPjIwMTUtMDQtMTZUMjE6MzI6MjArMDI6MDA8L3htcDpDcmVhdGVEYXRlPgogICAgICAgICA8eG1wOk1ldGFkYXRhRGF0ZT4yMDE2LTA1LTA3VDIzOjExOjMzKzAyOjAwPC94bXA6TWV0YWRhdGFEYXRlPgogICAgICAgICA8eG1wOk1vZGlmeURhdGU+MjAxNi0wNS0wN1QyMzoxMTozMyswMjowMDwveG1wOk1vZGlmeURhdGU+CiAgICAgICAgIDxkYzpmb3JtYXQ+aW1hZ2UvcG5nPC9kYzpmb3JtYXQ+CiAgICAgICAgIDx4bXBNTTpJbnN0YW5jZUlEPnhtcC5paWQ6ZWEzYzU1NmMtYThiNS00N2I1LTlhYzQtNjg0M2RmNjU1NzIzPC94bXBNTTpJbnN0YW5jZUlEPgogICAgICAgICA8eG1wTU06RG9jdW1lbnRJRD54bXAuZGlkOjY0MkZDRDgzMUEyMTY4MTE4MDgzRkE4NTcwMjg4RkI4PC94bXBNTTpEb2N1bWVudElEPgogICAgICAgICA8eG1wTU06T3JpZ2luYWxEb2N1bWVudElEPnhtcC5kaWQ6NjQyRkNEODMxQTIxNjgxMTgwODNGQTg1NzAyODhGQjg8L3htcE1NOk9yaWdpbmFsRG9jdW1lbnRJRD4KICAgICAgICAgPHhtcE1NOkhpc3Rvcnk+CiAgICAgICAgICAgIDxyZGY6U2VxPgogICAgICAgICAgICAgICA8cmRmOmxpIHJkZjpwYXJzZVR5cGU9IlJlc291cmNlIj4KICAgICAgICAgICAgICAgICAgPHN0RXZ0OmFjdGlvbj5jcmVhdGVkPC9zdEV2dDphY3Rpb24+CiAgICAgICAgICAgICAgICAgIDxzdEV2dDppbnN0YW5jZUlEPnhtcC5paWQ6NjQyRkNEODMxQTIxNjgxMTgwODNGQTg1NzAyODhGQjg8L3N0RXZ0Omluc3RhbmNlSUQ+CiAgICAgICAgICAgICAgICAgIDxzdEV2dDp3aGVuPjIwMTUtMDQtMTZUMjE6MzI6MjArMDI6MDA8L3N0RXZ0OndoZW4+CiAgICAgICAgICAgICAgICAgIDxzdEV2dDpzb2Z0d2FyZUFnZW50PkFkb2JlIFBob3Rvc2hvcCBDUzYgKE1hY2ludG9zaCk8L3N0RXZ0OnNvZnR3YXJlQWdlbnQ+CiAgICAgICAgICAgICAgIDwvcmRmOmxpPgogICAgICAgICAgICAgICA8cmRmOmxpIHJkZjpwYXJzZVR5cGU9IlJlc291cmNlIj4KICAgICAgICAgICAgICAgICAgPHN0RXZ0OmFjdGlvbj5zYXZlZDwvc3RFdnQ6YWN0aW9uPgogICAgICAgICAgICAgICAgICA8c3RFdnQ6aW5zdGFuY2VJRD54bXAuaWlkOjZCMkZDRDgzMUEyMTY4MTE4MDgzRkE4NTcwMjg4RkI4PC9zdEV2dDppbnN0YW5jZUlEPgogICAgICAgICAgICAgICAgICA8c3RFdnQ6d2hlbj4yMDE1LTA0LTE2VDIzOjA0OjI0KzAyOjAwPC9zdEV2dDp3aGVuPgogICAgICAgICAgICAgICAgICA8c3RFdnQ6c29mdHdhcmVBZ2VudD5BZG9iZSBQaG90b3Nob3AgQ1M2IChNYWNpbnRvc2gpPC9zdEV2dDpzb2Z0d2FyZUFnZW50PgogICAgICAgICAgICAgICAgICA8c3RFdnQ6Y2hhbmdlZD4vPC9zdEV2dDpjaGFuZ2VkPgogICAgICAgICAgICAgICA8L3JkZjpsaT4KICAgICAgICAgICAgICAgPHJkZjpsaSByZGY6cGFyc2VUeXBlPSJSZXNvdXJjZSI+CiAgICAgICAgICAgICAgICAgIDxzdEV2dDphY3Rpb24+c2F2ZWQ8L3N0RXZ0OmFjdGlvbj4KICAgICAgICAgICAgICAgICAgPHN0RXZ0Omluc3RhbmNlSUQ+eG1wLmlpZDpkNjMzZTQ5My1hMDA0LTQ5NzgtYjQ2Ni0wNzc2NjMwMzAxYzY8L3N0RXZ0Omluc3RhbmNlSUQ+CiAgICAgICAgICAgICAgICAgIDxzdEV2dDp3aGVuPjIwMTYtMDUtMDdUMjM6MTE6MzMrMDI6MDA8L3N0RXZ0OndoZW4+CiAgICAgICAgICAgICAgICAgIDxzdEV2dDpzb2Z0d2FyZUFnZW50PkFkb2JlIFBob3Rvc2hvcCBDQyAoTWFjaW50b3NoKTwvc3RFdnQ6c29mdHdhcmVBZ2VudD4KICAgICAgICAgICAgICAgICAgPHN0RXZ0OmNoYW5nZWQ+Lzwvc3RFdnQ6Y2hhbmdlZD4KICAgICAgICAgICAgICAgPC9yZGY6bGk+CiAgICAgICAgICAgICAgIDxyZGY6bGkgcmRmOnBhcnNlVHlwZT0iUmVzb3VyY2UiPgogICAgICAgICAgICAgICAgICA8c3RFdnQ6YWN0aW9uPmNvbnZlcnRlZDwvc3RFdnQ6YWN0aW9uPgogICAgICAgICAgICAgICAgICA8c3RFdnQ6cGFyYW1ldGVycz5mcm9tIGFwcGxpY2F0aW9uL3ZuZC5hZG9iZS5waG90b3Nob3AgdG8gaW1hZ2UvcG5nPC9zdEV2dDpwYXJhbWV0ZXJzPgogICAgICAgICAgICAgICA8L3JkZjpsaT4KICAgICAgICAgICAgICAgPHJkZjpsaSByZGY6cGFyc2VUeXBlPSJSZXNvdXJjZSI+CiAgICAgICAgICAgICAgICAgIDxzdEV2dDphY3Rpb24+ZGVyaXZlZDwvc3RFdnQ6YWN0aW9uPgogICAgICAgICAgICAgICAgICA8c3RFdnQ6cGFyYW1ldGVycz5jb252ZXJ0ZWQgZnJvbSBhcHBsaWNhdGlvbi92bmQuYWRvYmUucGhvdG9zaG9wIHRvIGltYWdlL3BuZzwvc3RFdnQ6cGFyYW1ldGVycz4KICAgICAgICAgICAgICAgPC9yZGY6bGk+CiAgICAgICAgICAgICAgIDxyZGY6bGkgcmRmOnBhcnNlVHlwZT0iUmVzb3VyY2UiPgogICAgICAgICAgICAgICAgICA8c3RFdnQ6YWN0aW9uPnNhdmVkPC9zdEV2dDphY3Rpb24+CiAgICAgICAgICAgICAgICAgIDxzdEV2dDppbnN0YW5jZUlEPnhtcC5paWQ6ZWEzYzU1NmMtYThiNS00N2I1LTlhYzQtNjg0M2RmNjU1NzIzPC9zdEV2dDppbnN0YW5jZUlEPgogICAgICAgICAgICAgICAgICA8c3RFdnQ6d2hlbj4yMDE2LTA1LTA3VDIzOjExOjMzKzAyOjAwPC9zdEV2dDp3aGVuPgogICAgICAgICAgICAgICAgICA8c3RFdnQ6c29mdHdhcmVBZ2VudD5BZG9iZSBQaG90b3Nob3AgQ0MgKE1hY2ludG9zaCk8L3N0RXZ0OnNvZnR3YXJlQWdlbnQ+CiAgICAgICAgICAgICAgICAgIDxzdEV2dDpjaGFuZ2VkPi88L3N0RXZ0OmNoYW5nZWQ+CiAgICAgICAgICAgICAgIDwvcmRmOmxpPgogICAgICAgICAgICA8L3JkZjpTZXE+CiAgICAgICAgIDwveG1wTU06SGlzdG9yeT4KICAgICAgICAgPHhtcE1NOkRlcml2ZWRGcm9tIHJkZjpwYXJzZVR5cGU9IlJlc291cmNlIj4KICAgICAgICAgICAgPHN0UmVmOmluc3RhbmNlSUQ+eG1wLmlpZDpkNjMzZTQ5My1hMDA0LTQ5NzgtYjQ2Ni0wNzc2NjMwMzAxYzY8L3N0UmVmOmluc3RhbmNlSUQ+CiAgICAgICAgICAgIDxzdFJlZjpkb2N1bWVudElEPnhtcC5kaWQ6NjQyRkNEODMxQTIxNjgxMTgwODNGQTg1NzAyODhGQjg8L3N0UmVmOmRvY3VtZW50SUQ+CiAgICAgICAgICAgIDxzdFJlZjpvcmlnaW5hbERvY3VtZW50SUQ+eG1wLmRpZDo2NDJGQ0Q4MzFBMjE2ODExODA4M0ZBODU3MDI4OEZCODwvc3RSZWY6b3JpZ2luYWxEb2N1bWVudElEPgogICAgICAgICA8L3htcE1NOkRlcml2ZWRGcm9tPgogICAgICAgICA8cGhvdG9zaG9wOkNvbG9yTW9kZT4zPC9waG90b3Nob3A6Q29sb3JNb2RlPgogICAgICAgICA8cGhvdG9zaG9wOklDQ1Byb2ZpbGU+c1JHQiBJRUM2MTk2Ni0yLjE8L3Bob3Rvc2hvcDpJQ0NQcm9maWxlPgogICAgICAgICA8cGhvdG9zaG9wOkRvY3VtZW50QW5jZXN0b3JzPgogICAgICAgICAgICA8cmRmOkJhZz4KICAgICAgICAgICAgICAgPHJkZjpsaT4xN0RDMDBBQUY1MkQ3NTM4RThDQjAxQzRGMzZDMzJCQjwvcmRmOmxpPgogICAgICAgICAgICAgICA8cmRmOmxpPjJCRjA1OEFFQzdFODFFN0RBODEwQ0JFNEE1NTU4MzlCPC9yZGY6bGk+CiAgICAgICAgICAgICAgIDxyZGY6bGk+MzI2NjhGQTA4REM4QTg4Qjc5RTU1Nzg2OEY5NkI5Qjg8L3JkZjpsaT4KICAgICAgICAgICAgICAgPHJkZjpsaT40RDYxMUYwRkU5RTJERTBCQUFCQkZCMkM4RTQ5QzQwRTwvcmRmOmxpPgogICAgICAgICAgICAgICA8cmRmOmxpPjkyMjUxNEQ1RTE5QzMzODQ5MUMzQ0VCNDJBNDFCOTM0PC9yZGY6bGk+CiAgICAgICAgICAgICAgIDxyZGY6bGk+RUNCQTQ1MjNBMUIzMzU4ODIzRkM5OUY1MzQ0NDg5REM8L3JkZjpsaT4KICAgICAgICAgICAgICAgPHJkZjpsaT54bXAuZGlkOjI3QUZGOTFDMENCRTExRTRBQ0RBQ0MxOTBBM0M1NDE5PC9yZGY6bGk+CiAgICAgICAgICAgICAgIDxyZGY6bGk+eG1wLmRpZDo1QTEwOTMzMzQ2MjA2ODExOERCQkQ5ODVDODVGNDlEODwvcmRmOmxpPgogICAgICAgICAgICAgICA8cmRmOmxpPnhtcC5kaWQ6NkNDMjM1NDM5MDc0MTFFNDhGNjc4QjhCNUQyNjZFOTQ8L3JkZjpsaT4KICAgICAgICAgICAgICAgPHJkZjpsaT54bXAuZGlkOjc2QkYyMDQyOURDMUUyMTFBQTQ4REE3RUI3MzA5M0E2PC9yZGY6bGk+CiAgICAgICAgICAgICAgIDxyZGY6bGk+eG1wLmRpZDpGQjdGMTE3NDA3MjA2ODExQkIyOEUyRjM4RjQ3M0JFMTwvcmRmOmxpPgogICAgICAgICAgICA8L3JkZjpCYWc+CiAgICAgICAgIDwvcGhvdG9zaG9wOkRvY3VtZW50QW5jZXN0b3JzPgogICAgICAgICA8dGlmZjpPcmllbnRhdGlvbj4xPC90aWZmOk9yaWVudGF0aW9uPgogICAgICAgICA8dGlmZjpYUmVzb2x1dGlvbj4xNDQwMDAwLzEwMDAwPC90aWZmOlhSZXNvbHV0aW9uPgogICAgICAgICA8dGlmZjpZUmVzb2x1dGlvbj4xNDQwMDAwLzEwMDAwPC90aWZmOllSZXNvbHV0aW9uPgogICAgICAgICA8dGlmZjpSZXNvbHV0aW9uVW5pdD4yPC90aWZmOlJlc29sdXRpb25Vbml0PgogICAgICAgICA8ZXhpZjpDb2xvclNwYWNlPjE8L2V4aWY6Q29sb3JTcGFjZT4KICAgICAgICAgPGV4aWY6UGl4ZWxYRGltZW5zaW9uPjIwMjwvZXhpZjpQaXhlbFhEaW1lbnNpb24+CiAgICAgICAgIDxleGlmOlBpeGVsWURpbWVuc2lvbj4yNzwvZXhpZjpQaXhlbFlEaW1lbnNpb24+CiAgICAgIDwvcmRmOkRlc2NyaXB0aW9uPgogICA8L3JkZjpSREY+CjwveDp4bXBtZXRhPgogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg)HTML"
R"HTML(ICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg)HTML"
R"HTML(ICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKICAgICAgICAgICAgICAgICAgICAgICAgICAgIAo8P3hwYWNrZXQgZW5kPSJ3Ij8+a/CbkQAAACBjSFJNAAB6JQAAgIMAAPn/AACA6QAAdTAAAOpgAAA6mAAAF2+SX8VGAAAHyUlEQVR42uyce4xV1RXGfzMMIA8tLwVCjRqpVdAIlIemTUQsKvXdarHU2vGRamtLi69WG+sjtom1jYj2YawRRUPVahVqC1KBQAWRV60KxkiVQhnLY2BQYHjI1z/2uu3NzZx79rln7+udZL7k5Mzcc8531tlnr33WWnutXSdpOuHxHWB3yW+dgDOAs4GRwGeBfkA9sBdoBt4AlgN/BFYBSuCvVOZmYCuwGngF2Jnh2p4m+5nAMOBYoDdQZ/JvAl4HXgaeBjYHkrktrAKmJRwbDpwHjAFOBI4ADgE+BrYDbwPLgOeApWXauC2caNyft7/7F3G3AO8Afwf+DLxk7dIWJgMjMty3BfgQaALesudPe3dXA18I1uKKg16SsK2bpJsl/TsjxxpJjZI6FXEVthDYJekhSf3b4C/eBkm6X9JHGbj3SfqdpAGBZS7g+RIZ6yR9TdLqjDxvSjov5fmRdIGkJRm5t0u6W1LfNviez/n8+yUtsP7RNUHm6SEbPLainC7pXzm5lksaGkFRCmiWNDahsb8raWcO7q2SJkRWlGMlLc3JN11S9zaef6CkOTm5t0i6JLCiFKNJ0qTYilJPPEwG/gocmZNnpJkKEyLJ2RuYY6ZKAV2AGcADwKE5uPsCfwK+Hkn2ccBK4JScPN80ObsX/TbaTNSzcnL3M1P0HjNTQ2MA8KTdo3uszlwfUUnuD8jfA5hl/kEMdAVm2r7OlOSygG38aASZT7PO/alAfKcDj9nzDwfmmQ8SCjcDv4w4MF9i/mGPairKGnNcu1pjTQb2ZOC9M4KsDcAz5kTHwDHAlcAtwFcDc3cOzDcI+APQLTDvxcCN5ugfFqGNpwBXRFSWU4DHYxDXSSqNemwETrYIUU+gFTgAnGMj2CeNecD4SNzvmanYQAdioQVYG8BcLIevAOebSRlNUaYAU4FvAw8CW4CxFla82JSnAx2oZTQBu4DBMRXli2brvQkMtd9uB+7qaP8OtCM0mCUUjKwUR9l+oSnKQWBxkW1cam+3Ah9YxOGIlPttAvZ5yOXDVW0IWJ/j+qOrJGcz2SZS/zdoFr37JGw30ykEVzl8YP2qHAbgJjuTMBJYEahNW0mYt2iQVC9pnKQTLC59gk30lGKhHZ+SEoreIKmLx+RWIX7fqtrCC56yJ23VwEFJQyqUb7AH/4gMfItyPMdYD/47q/juF9YnaOJTQB9gvjleo4EXU5zck1O0cqbn16RgY86psS/Ko9Q+luIilpUg7f2txaWO+GJG5GedXs2GTQoPf9nMpFUWCVqGC5+Ww+Epx1dmlG1FjXXC5e1AUZbluPbwwO/jtcjP+l6FJmYwH6WAzriJJ1+kTfRsySjbRzXWCXe0A0XJ03EO8fB9sqClCs/bQpz5Hu8vSiXYnXK8X0a+XjXWCXu3A0XJI+PBwO+vT+Rn7eTxFaxJRdmccnx0Rr5RVexg68zULIcx7UBR8si4MfD7iP3+Rnl8BatiegHs93AO37X9P1LOmwjc6unQDyTe7HspXsbldf0auKjMeY3As56Dz8Pm/P/NUwafdgaXUnR8ymA0xJPrMlx60kNm5r6Vcv5xuNn0Vz2fqTHye5sSYHD0Ne/fTQtbvp8hHDjSI8x2myfX76sU9ltcdM/ve5x/jofs1xadv0TS+RZqD9HOXSR9mMI1P6GGp3jrVVQftEPST612ZlMK96uSOnvIeWnO95IWHp4Y4N2PzRI+D6kodZLWpfB9LOmaMhz1kn6RswF2W0FPo6Qfe8w7DLN7f9r+L4cWSePLyH92wvzPmoDt/KRHG8woU9DU05SpFHusNicNT5fhxgaT3ZE6cRdJN0k64MGxMaSitJXCUoz1ZJtR/gFwn6e58ytgCW62tz8uzft60uP5PpGQ4kDAalzpbhJeAC60v59LMb/AzdDPxMXxV1ukaShwDfAtKqu52IbL2vXBcFw2t0/49F5cSe4Gc64nAD8hf5bA+8Y917gPw5X2Xmkmdl7cg8stLKAv8BngXFx2SBrWWjj7GxnuURahFaWb2cdHR7RN07KHSxWlkfTJwhHW6Yfg6t47sofjhnRjZw9fgJsLDJY9HLpwaw9wlUeosVLsBK7NeM1M0udwbrf9GuLU0oTGax5RxkrxPftixHTC/xOR/zFckV/NhocLmA/cEIH3AK6K7Z8Zr9sL/NZjBCqMcD/DFYiFRGtgviZriz0ROtmDuHKKGLPe9xE3FWiBmcC0B0UBV89yfcAvyy5cIc5LFV7/GwvBlsMdtj9oodMnAsm+P5DdXopFuGK6HYH4ZpuPBS7daHzgkf/nkQbQAmZYe+xtT4pSGD3ONGcvD1bgJtL+knMEfirlnLOKvir7zBG8jnypNE3W4WZFauMF5l+9kpOn8BXZV2LeDTeHPQ+24kqrf0i2NcR88Y75I5dH+MIWhXDChS2Ttu6SfmTLylRjXa8dOeZ55ias6zXNY/6iNNQ6TVKfKq7rNVHSygqWghrXDtf12itptq1l1lCNdb3qJE0to0fNhKtsbMCtFDkBl34wmP8XZ2VdKXJqSkDhloRjt1mosRzutlGwFIcCX8JVgH4Ol03dq8gH2WgRs3m4hR+2ZZA5K94AHkk4NgwXRj0VF7YurOZ4ABeKX4tLx3+W7BnRoVaKvAo4KaOP12IBjNdxWQRpX49JZE+bSsR/BwB9ObYSoZ1bLQAAAABJRU5ErkJggg==" alt="FORCECODE" class="fc-logo">
    <span class="dot">·</span><span class="fc-url">forcecode.sk</span>
  </a>
</footer>

<div class="modal" id="modal">
  <div class="sheet">
    <div class="sheet-head">
      <div>
        <h2 data-i18n="settings">Nastavenia</h2>
        <p data-i18n="settingsNote">Všetko sa ukladá lokálne v tomto prehliadači.</p>
      </div>
      <button class="icon-btn" id="closeSettings">×</button>
    </div>

    <label class="field">
      <span data-i18n="api">API server</span>
      <input id="api" type="text" placeholder="http://127.0.0.1:1234">
    </label>

    <button class="ghost wide-btn" id="openModels" data-i18n="manageModels">Manage models</button>

    <div class="grid">
      <label class="field"><span>temperature</span><input id="temp" type="number" step="0.05" value="0.7"></label>
      <label class="field"><span>top-k</span><input id="topk" type="number" value="40"></label>
      <label class="field"><span>top-p</span><input id="topp" type="number" step="0.05" value="0.9"></label>
      <label class="field"><span>max tokens</span><input id="maxtok" type="number" min="1" max="100000" value="50000"></label>
    </div>
    <p class="muted-note" id="maxtokHint" hidden></p>

    <label class="switch"><input type="checkbox" id="samplingAuto"><span data-i18n="samplingAuto">Use model sampling defaults</span></label>
    <label class="switch"><input type="checkbox" id="nothink"><span data-i18n="thinking">Reasoning</span></label>
    <label class="switch"><input type="checkbox" id="raw"><span>raw (bez chat šablóny)</span></label>
    <label class="switch"><input type="checkbox" id="anim" checked><span data-i18n="anim">Animované pozadie</span></label>

    <div class="tools-head">
      <b data-i18n="tools">Tools</b>
      <span data-i18n="toolsNote">Model ich môže volať počas odpovede.</span>
    </div>
    <label class="switch"><input type="checkbox" id="toolFetch"><span>fetch_url <em>– načíta URL (server)</em></span></label>
    <label class="switch"><input type="checkbox" id="toolSearch"><span>web_search <em>– DuckDuckGo</em></span></label>
    <label class="field"><span data-i18n="searchEngine">Search engine</span>
      <select id="searchEngine">
        <option value="ddg" selected>ddg (DuckDuckGo)</option>
        <option value="mojeek">mojeek</option>
        <option value="searxng">searxng (self-hosted)</option>
        <option value="custom">custom URL template</option>
      </select>
    </label>
    <label class="field"><span data-i18n="searxngUrl">SearXNG base URL</span>
      <input id="searxngUrl" type="text" placeholder="http://127.0.0.1:8888">
    </label>
    <label class="field"><span data-i18n="searchCustomUrl">Custom search URL template ({query})</span>
      <input id="searchCustomUrl" type="text" placeholder="https://example.com/search?q={query}">
    </label>
    <label class="switch"><input type="checkbox" id="toolTime"><span>get_time <em>– aktuálny čas</em></span></label>
    <label class="switch"><input type="checkbox" id="toolScreenshot"><span data-i18n="screenshot">screenshot</span></label>
    <p class="muted-note" data-i18n="screenshotNote">Captures your screen. The model receives only the file path, not the image.</p>
    <p class="muted-note" data-i18n="toolTempNote">Tool calls use temperature up to 0.3 for reliability; chat answers keep your setting.</p>

    <div class="tools-head">
      <b data-i18n="schedTitle">Scheduled tasks</b>
      <span data-i18n="schedNote">The aultrai server runs them - the server must be running with a loaded model. They keep running when this window is closed.</span>
    </div>
    <div class="muted-note" id="schedStatus"></div>
    <div class="sched-list" id="schedList"></div>
    <div class="sched-actions">
      <button class="ghost" id="schedAdd" data-i18n="schedAdd">+ New task</button>
      <button class="ghost" id="schedRefresh" data-i18n="refresh">Refresh</button>
    </div>
    <div class="sched-editor" id="schedEditor" hidden>
      <label class="field"><span data-i18n="schedName">Name</span>
        <input id="schedName" type="text" maxlength="120" placeholder="Morning news"></label>
      <label class="field"><span data-i18n="schedPrompt">Prompt</span>
        <textarea id="schedPrompt" rows="4" placeholder="Check the news and summarize what matters."></textarea></label>
      <label class="field"><span data-i18n="schedWhen">When</span>
        <select id="schedKind">
          <option value="daily">Daily at a time</option>
          <option value="every">Every N minutes</option>
          <option value="once">Once at a date/time</option>
        </select>
      </label>
      <div class="sched-row" id="schedDailyRow">
        <label class="field"><span data-i18n="schedTime">Time</span>
          <input id="schedAt" type="time" value="07:00"></label>
        <div class="field"><span data-i18n="schedDays">Days</span>
          <div class="sched-days" id="schedDays"></div></div>
      </div>
      <label class="field" id="schedEveryRow" hidden><span data-i18n="schedEvery">Every N minutes</span>
        <input id="schedEvery" type="number" min="1" max="10080" value="60"></label>
      <label class="field" id="schedOnceRow" hidden><span data-i18n="schedOnce">Run once at</span>
        <input id="schedOnce" type="datetime-local"></label>
      <label class="switch"><input type="checkbox" id="schedTools" checked><span data-i18n="schedTools">Allow tool calls</span></label>
      <label class="switch"><input type="checkbox" id="schedMcp" checked><span data-i18n="schedMcp">Use MCP tools (from the server's MCP servers)</span></label>
      <label class="field"><span data-i18n="schedConv">Output folder (conversation id)</span>
        <input id="schedConv" type="text" placeholder="scheduled"></label>
      <label class="switch"><input type="checkbox" id="schedEnabled" checked><span data-i18n="schedEnabled">Enabled</span></label>
      <div class="sched-actions">
        <button class="ghost" id="schedCancel" data-i18n="cancel">Cancel</button>
        <button id="schedSave" data-i18n="schedSave">Save task</button>
      </div>
)HTML"
R"HTML(      <div class="muted-note" id="schedEditorHint"></div>
    </div>

    <div class="sheet-actions">
      <button class="ghost" id="resetSettings" data-i18n="reset">Obnoviť predvolené</button>
      <button id="saveSettings" data-i18n="save">Uložiť</button>
    </div>
  </div>
</div>

<div class="modal" id="modelsModal">
  <div class="sheet wide">
    <div class="sheet-head">
      <div>
        <h2 data-i18n="modelsTitle">Models</h2>
        <p data-i18n="modelsNote">Pick a GGUF file on this machine and load it into the engine.</p>
        <p class="muted-note" data-i18n="firstRunNote">First run: open one GGUF file. No folder setup is required.</p>
      </div>
      <button class="icon-btn" id="closeModels">x</button>
    </div>

    <div class="models-dir-row">
      <button class="pick-btn" id="pickModel" data-i18n="openModelFile">Open model file…</button>
      <button class="ghost" id="addFileToggle" data-i18n="addFile">Add file</button>
    </div>
    <div class="muted-note" id="pickHint"></div>

    <div id="addFilePanel" hidden>
      <div class="models-dir-row">
        <label class="field grow">
          <span data-i18n="addFilePath">Model file path</span>
          <input id="addFilePath" type="text" spellcheck="false" placeholder="C:\models\model.gguf">
        </label>
        <button class="ghost" id="addFileLoad" data-i18n="loadPath">Load</button>
        <button class="ghost" id="addFileBrowse" data-i18n="browse">Browse</button>
      </div>
    </div>

    <div class="models-dir-row">
      <label class="field grow">
        <span data-i18n="modelPath">Absolute path (fallback)</span>
        <input id="modelPathInput" type="text" spellcheck="false" placeholder="/models/model.gguf or C:\models\model.gguf">
      </label>
      <button class="ghost" id="loadPathModel" data-i18n="loadPath">Load</button>
    </div>

    <div class="models-dir-row">
      <label class="field grow">
        <span data-i18n="plePath">N-gram/PLE shard (optional, --ple)</span>
        <input id="plePathInput" type="text" spellcheck="false" placeholder="C:\models\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file">
      </label>
      <button class="ghost" id="pickPle" data-i18n="openPleFile">Open</button>
    </div>
    <div class="muted-note" data-i18n="pleHint">For split Qwen4 GGUFs, also pick the n-gram shard. Without it the model will not load.</div>

    <div class="models-dir-row">
      <label class="field grow">
        <span data-i18n="draftPath">Draft model (optional)</span>
        <input id="draftPath" type="text" spellcheck="false" placeholder="C:\models\dspark-draft.gguf">
      </label>
      <button class="ghost" id="draftBrowse" data-i18n="browse">Browse</button>
    </div>
    <div class="muted-note" id="draftNote">DSpark draft GGUF for speculative decoding.</div>

    <div id="browsePanel" hidden>
      <div class="models-dir-row browse-head">
        <button class="ghost" id="browseUp" data-i18n="browseUp">Up</button>
        <span class="muted-note grow" id="browsePath"></span>
        <button class="ghost" id="browseClose" data-i18n="browseClose">Close</button>
      </div>
      <div class="model-list browse-list" id="browseList"></div>
    </div>

    <div class="models-dir-row ctx-row">
      <label class="field grow">
        <span><span data-i18n="context">Context</span> · <b id="ctxSliderVal">64k</b></span>
        <input id="ctxSlider" type="range" min="4096" max="262144" step="4096" value="65536">
      </label>
      <button class="ghost ctx-apply" id="ctxApply" data-i18n="apply" hidden>Apply</button>
      <span class="muted-note ctx-note" data-i18n="ctxNote">Move the slider, then Apply to reload with the new KV cache.</span>
    </div>

    <div class="models-dir-row ctx-row">
      <label class="field grow">
        <span><span data-i18n="weightsRam">Weights in RAM</span> · <b id="weightsSliderVal">100%</b></span>
        <input id="weightsSlider" type="range" min="10" max="100" step="10" value="100">
      </label>
      <span class="muted-note ctx-note" data-i18n="weightsRamNote">Rest is streamed from disk. Changing reloads the model.</span>
    </div>

    <div class="models-dir-row ctx-row">
      <label class="switch">
        <input type="checkbox" id="mtpToggle" checked>
        <span data-i18n="mtpOpt">MTP speculative decoding</span>
      </label>
      <label class="field">
        <span data-i18n="mtpDepth">Draft depth</span>
        <select id="mtpDepth">
          <option value="1" selected>1</option>
          <option value="2">2</option>
        </select>
      </label>
      <span class="muted-note ctx-note" id="mtpNote" data-i18n="mtpNote">On by default for models with a nextn/MTP block; the engine turns it off automatically for files without one. Changing reloads the model.</span>
    </div>

    <div class="loader" id="loader" hidden>
      <div class="loader-head">
        <span class="loader-title" id="loaderTitle">Loading model…</span>
        <span class="loader-time" id="loaderTime"></span>
      </div>
      <div class="loader-bar"><i></i></div>
      <div class="loader-phase" id="loaderPhase"></div>
    </div>

    <button class="adv-link" id="toggleAdvanced" data-i18n="advanced">Advanced: scan a folder</button>
    <div id="modelsAdvanced" hidden>
      <div class="models-dir-row">
        <label class="field grow">
          <span data-i18n="modelsDir">Models folder</span>
          <input id="modelsDir" type="text" spellcheck="false" placeholder="C:\models">
        </label>
        <button class="ghost" id="scanModels" data-i18n="scan">Scan</button>
      </div>
      <div class="model-list" id="modelList"></div>
      <div class="muted-note" id="modelHint"></div>
      <div class="sheet-actions">
        <button class="ghost" id="refreshModels" data-i18n="refresh">Refresh</button>
        <button id="loadModel" data-i18n="load">Load model</button>
      </div>
    </div>

    <div class="model-suggest">
      <div class="mc-main">
        <div class="mc-name">Qwen4-35B-A3B — GGUF (qwen4exp)</div>
        <div class="mc-meta" data-i18n="qwenNote">Architecture qwen4exp is supported. The ISTA-DASLab repo ships split GGUFs (IQ2_S ~12.5 GB, IQ3_XXS ~14.5 GB); pick the model file and pass the n-gram/PLE shard (--ple). No auto-download; MTP speculative decoding is on by default and context is limited by memory - run --info first.</div>
      </div>
      <a class="chip ghost" href="https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF" target="_blank" rel="noopener" data-i18n="openLink">Open</a>
    </div>
    <div class="muted-note" data-i18n="amdOnly">Vulkan compute is AMD (RADV) only; NVIDIA is not supported.</div>

    <div class="conn">
      <div class="tools-head">
        <b data-i18n="connectTitle">Use it from your editor</b>
        <span data-i18n="connectNote">OpenAI-compatible API. No API key required.</span>
      </div>
      <div class="conn-grid">
        <label class="field"><span data-i18n="baseUrl">Base URL</span>
          <div class="copy-row"><input id="connBase" readonly><button class="ghost copy" data-copy="connBase" data-i18n="copy">Copy</button></div>
        </label>
        <label class="field"><span data-i18n="modelId">Model</span>
          <div class="copy-row"><input id="connModel" readonly><button class="ghost copy" data-copy="connModel" data-i18n="copy">Copy</button></div>
        </label>
        <label class="field"><span data-i18n="apiKey">API key</span>
          <div class="copy-row"><input id="connKey" readonly value="not-needed"><button class="ghost copy" data-copy="connKey" data-i18n="copy">Copy</button></div>
        </label>
        <label class="field"><span data-i18n="context">Context</span><input id="connCtx" readonly></label>
      </div>
      <details class="snippet" open>
        <summary data-i18n="snippetContinue">Continue (VS Code / JetBrains)</summary>
        <pre><code id="snipContinue"></code></pre>
      </details>
      <details class="snippet">
        <summary data-i18n="snippetCline">Cline / Roo Code / OpenAI-compatible</summary>
        <pre><code id="snipCline"></code></pre>
      </details>
      <details class="snippet">
        <summary data-i18n="snippetCurl">cURL / OpenAI SDK</summary>
        <pre><code id="snipCurl"></code></pre>
      </details>
    </div>

    <div class="build-stamp" id="buildStamp">build -</div>
  </div>
</div>

<div class="toast" id="toast"></div>

<div class="drop-overlay" id="dropOverlay"><div class="dov-inner">Pusti súbory sem<br><span>priložia sa k správe</span></div></div>

<input type="file" id="file" accept="image/*,.pdf,.txt,.md,.json,.csv,.log" multiple hidden>
<script>
/* Aultrai chat renderer: safe markdown + dependency-free syntax highlighting.
 *
 * Security invariant: every character that comes from the model is escaped
 * before it reaches innerHTML. The only markup this file emits is the markup
 * it creates itself (spans, links, buttons, code wrappers).
 *
 * Loaded before app.js and embedded by tools/build_webui.py. Also usable from
 * Node for tests (module.exports at the bottom).
 */
(function (global) {
  'use strict';

  /* ------------------------------------------------------------- escaping */

  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function escRe(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }

  function safeUrl(u) {
    const s = String(u == null ? '' : u).trim();
    if (!/^(?:https?:\/\/|mailto:)/i.test(s)) return false;
    // Browsers strip controls/tabs and decode entities in hrefs. We escaped
    // entities already, but reject anything that is not a single clean token.
    return !/[\s\u0000-\u001f\u007f]/.test(s);
  }

  /* ---------------------------------------------------------- language map */

  const C_KW = 'auto break case char const continue default do double else enum extern float for goto if inline int long register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while class namespace public private protected virtual override final template typename using new delete try catch throw constexpr noexcept bool true false nullptr this operator friend mutable explicit static_cast reinterpret_cast const_cast dynamic_cast wchar_t char8_t char16_t char32_t uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t size_t ssize_t NULL';
  const JAVA_KW = 'abstract assert boolean break byte case catch char class const continue default do double else enum extends final finally float for goto if implements import instanceof int interface long native new package private protected public return short static strictfp super switch synchronized this throw throws transient try void volatile while var record sealed permits yield true false null';
  const CS_KW = 'abstract as base bool break byte case catch char checked class const continue decimal default delegate do double else enum event explicit extern false finally fixed float for foreach goto if implicit in int interface internal is lock long namespace new null object operator out override params private protected public readonly ref return sbyte sealed short sizeof stackalloc static string struct switch this throw true try typeof uint ulong unchecked unsafe ushort using var virtual void volatile while async await yield record init get set value nameof when';
  const RUST_KW = 'as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while yield macro_rules';
  const GO_KW = 'break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var true false nil iota';
)HTML"
R"HTML(  const KOTLIN_KW = 'as break class continue do else false for fun if in interface is null object package return super this throw true try typealias typeof val var when while by catch constructor delegate dynamic field file finally get import init param property receiver set setparam where actual abstract annotation companion const crossinline data enum expect external final infix inline inner internal lateinit noinline open operator out override private protected public reified sealed suspend tailrec vararg';
  const SWIFT_KW = 'associatedtype class deinit enum extension fileprivate func import init inout internal let open operator private protocol public rethrows static struct subscript typealias var break case continue default defer do else fallthrough for guard if in repeat return switch where while as Any catch false is nil super self Self throw throws true try';
  const PHP_KW = 'abstract and array as break callable case catch class clone const continue declare default do echo else elseif empty enddeclare endfor endforeach endif endswitch endwhile eval exit extends final finally fn for foreach function global goto if implements include include_once instanceof insteadof interface isset list match namespace new or print private protected public readonly require require_once return static switch throw trait try unset use var while xor yield true false null';
  const RUBY_KW = 'alias and begin break case class def defined do else elsif end ensure false for if in module next nil not or redo rescue retry return self super then true undef unless until when while yield require require_relative attr_accessor attr_reader attr_writer puts';
  const LUA_KW = 'and break do else elseif end false for function goto if in local nil not or repeat return then true until while';
  const SQL_KW = 'select from where insert into update delete create table drop alter add column index values set join inner left right outer full on as and or not null is in like between group by order having limit offset distinct union all case when then else end begin commit rollback transaction primary key foreign references unique default constraint cascade database schema view trigger procedure function returns declare if exists with recursive over partition window asc desc';
  const BASH_KW = 'if then else elif fi for while until do done case esac function in select time coproc return local export readonly declare typeset unset shift source alias break continue exit true false';
  const GENERIC_KW = 'abstract and as async await bool break byte case catch char class const continue crate data def default defer delete do double dyn else elif end enum event except explicit export extends extern false final finally float fn for foreach from func function go goto if impl implements import in init inner instanceof int interface is lambda let local long loop match mod module move mut namespace native new next nil no none not null object of on open operator or override package params pass private protected pub public raise readonly record ref register return self select short signed sizeof static struct super switch synchronized template then this throw throws trait true try type typeof union unsafe until use using val var virtual void volatile where while with yield';
  const PY_KW = 'and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield match case';
  const JS_KW = 'await break case catch class const continue debugger default delete do else export extends false finally for from function get if implements import in instanceof interface let new null of package private protected public return set static super switch this throw true try typeof undefined var void while with yield async';
  const TS_KW = JS_KW + ' abstract any as boolean declare enum keyof namespace never number object readonly string symbol type unknown';

  const LANGS = {
    python: { label: 'Python', file: 'snake.py', kw: PY_KW, line: '#', triple: true, at: true, backtick: false },
    javascript: { label: 'JavaScript', file: 'snippet.js', kw: JS_KW, line: '//', block: true, template: true },
    typescript: { label: 'TypeScript', file: 'snippet.ts', kw: TS_KW, line: '//', block: true, template: true },
    java: { label: 'Java', file: 'Main.java', kw: JAVA_KW, types: 'String Object Integer Long Double Float Boolean Byte Short Character List Map Set ArrayList HashMap HashSet Optional Stream System Math', line: '//', block: true, at: true },
    csharp: { label: 'C#', file: 'Program.cs', kw: CS_KW, types: 'String Int32 Int64 Double Boolean List Dictionary IEnumerable Task Console Math', line: '//', block: true, at: true, verbatim: true },
    rust: { label: 'Rust', file: 'main.rs', kw: RUST_KW, types: 'String str Vec Option Result Box Rc Arc HashMap HashSet i8 i16 i32 i64 i128 isize u8 u16 u32 u64 u128 usize f32 f64 bool char', line: '//', block: true, special: 'rust' },
    go: { label: 'Go', file: 'main.go', kw: GO_KW, types: 'string int int8 int16 int32 int64 uint uint8 uint16 uint32 uint64 uintptr byte rune float32 float64 complex64 complex128 bool error any', line: '//', block: true },
    kotlin: { label: 'Kotlin', file: 'Main.kt', kw: KOTLIN_KW, types: 'String Int Long Double Float Boolean List MutableList Map Set Any Unit', line: '//', block: true, at: true },
    swift: { label: 'Swift', file: 'main.swift', kw: SWIFT_KW, types: 'String Int Double Float Bool Array Dictionary Set Optional', line: '//', block: true, at: true },
    php: { label: 'PHP', file: 'index.php', kw: PHP_KW, line: '//', block: true, special: 'php', backtick: false },
    ruby: { label: 'Ruby', file: 'script.rb', kw: RUBY_KW, line: '#', special: 'ruby' },
    lua: { label: 'Lua', file: 'script.lua', kw: LUA_KW, line: '--', luaBlock: true, special: 'lua' },
    sql: { label: 'SQL', file: 'query.sql', kw: SQL_KW, line: '--', block: true, ci: true },
    bash: { label: 'Bash', file: 'script.sh', kw: BASH_KW, line: '#', special: 'bash' },
    c: { label: 'C', file: 'main.c', kw: C_KW, line: '//', block: true },
    cpp: { label: 'C++', file: 'main.cpp', kw: C_KW + ' std string vector map unordered_map unique_ptr shared_ptr make_unique make_shared', line: '//', block: true },
    json: { label: 'JSON', file: 'data.json', special: 'json' },
    yaml: { label: 'YAML', file: 'config.yaml', kw: '', line: '#', special: 'yaml' },
    toml: { label: 'TOML', file: 'config.toml', kw: '', line: '#', special: 'toml' },
    dockerfile: { label: 'Dockerfile', file: 'Dockerfile', kw: '', line: '#', special: 'dockerfile', ci: true },
    makefile: { label: 'Makefile', file: 'Makefile', kw: '', line: '#', special: 'makefile' },
    ini: { label: 'INI', file: 'config.ini', kw: '', line: [';', '#'], special: 'ini' },
    html: { label: 'HTML', file: 'page.html', special: 'html', ci: true },
    xml: { label: 'XML', file: 'document.xml', special: 'html', ci: true },
    css: { label: 'CSS', file: 'styles.css', special: 'css' },
    markdown: { label: 'Markdown', file: 'notes.md', special: 'markdown' },
    text: { label: 'Text', file: 'notes.txt', plain: true },
    generic: { label: 'Code', file: 'notes.txt', kw: GENERIC_KW, line: ['//', '#'], block: true, template: true }
  };

  const ALIASES = {
    py: 'python', python: 'python', python3: 'python',
    js: 'javascript', javascript: 'javascript', mjs: 'javascript', cjs: 'javascript', node: 'javascript', jsx: 'javascript',
    ts: 'typescript', typescript: 'typescript', tsx: 'typescript',
    java: 'java',
    cs: 'csharp', csharp: 'csharp', 'c#': 'csharp', dotnet: 'csharp',
    rs: 'rust', rust: 'rust',
    go: 'go', golang: 'go',
    kt: 'kotlin', kts: 'kotlin', kotlin: 'kotlin',
    swift: 'swift',
    php: 'php',
    rb: 'ruby', ruby: 'ruby',
    lua: 'lua',
    sql: 'sql', mysql: 'sql', postgres: 'sql', postgresql: 'sql', sqlite: 'sql', plsql: 'sql',
    yml: 'yaml', yaml: 'yaml',
    toml: 'toml',
    dockerfile: 'dockerfile', docker: 'dockerfile', containerfile: 'dockerfile',
    make: 'makefile', makefile: 'makefile', mk: 'makefile', gnumake: 'makefile',
    ini: 'ini', cfg: 'ini', conf: 'ini',
    html: 'html', htm: 'html', xhtml: 'html', vue: 'html', svelte: 'html',
    xml: 'xml', svg: 'xml', xsl: 'xml', plist: 'xml',
    css: 'css', scss: 'css', sass: 'css', less: 'css',
    md: 'markdown', markdown: 'markdown', mdx: 'markdown',
    json: 'json', jsonc: 'json', json5: 'json',
    sh: 'bash', shell: 'bash', bash: 'bash', zsh: 'bash', console: 'bash', shellsession: 'bash',
    c: 'c', h: 'c',
    cpp: 'cpp', 'c++': 'cpp', cc: 'cpp', cxx: 'cpp', hpp: 'cpp', hh: 'cpp', hxx: 'cpp',
    text: 'text', txt: 'text', plain: 'text', plaintext: 'text'
  };

  const FILE_NAMES = {
    python: 'snake.py', java: 'Main.java', csharp: 'Program.cs', rust: 'main.rs',
    go: 'main.go', kotlin: 'Main.kt', swift: 'main.swift', php: 'index.php',
    ruby: 'script.rb', lua: 'script.lua', sql: 'query.sql', yaml: 'config.yaml',
    toml: 'config.toml', dockerfile: 'Dockerfile', makefile: 'Makefile',
    ini: 'config.ini', html: 'page.html', xml: 'document.xml', css: 'styles.css',
    markdown: 'notes.md', json: 'data.json', bash: 'script.sh', c: 'main.c',
    cpp: 'main.cpp', javascript: 'snippet.js', typescript: 'snippet.ts',
    text: 'notes.txt', generic: 'notes.txt'
  };

  function cleanTag(tag) {
    return String(tag == null ? '' : tag)
      .trim().toLowerCase()
      .replace(/^\{?\.?/, '')
      .replace(/\}?$/, '')
      .replace(/^language-/, '')
      .replace(/[^a-z0-9_+#.-]/g, '')
      .slice(0, 24);
  }

  function normLang(tag) {
    const t = cleanTag(tag);
    if (!t) return '';
    if (ALIASES[t]) return ALIASES[t];
    if (LANGS[t]) return t;
    return 'generic';
  }

  function langLabel(tag) {
    const t = cleanTag(tag);
    const id = normLang(t);
    if (id && id !== 'generic' && LANGS[id] && LANGS[id].label) return LANGS[id].label;
    return t || 'code';
  }

  /* --------------------------------------------------------- tokenizer core */

  const SPECIAL = {
    json: [
      ['"(?:\\\\.|[^"\\\\\\n])*"(?=\\s*:)', 'tok-key'],
      ['"(?:\\\\.|[^"\\\\\\n])*"', 'tok-str'],
      ['\\b(?:true|false|null)\\b', 'tok-key'],
      ['-?\\b\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?\\b', 'tok-num']
    ],
    html: [
      ['<!--[\\s\\S]*?(?:-->|$)', 'tok-com'],
      ['<!\\[CDATA\\[[\\s\\S]*?(?:\\]\\]>|$)', 'tok-com'],
      ['<![A-Za-z][^>\\n]*>', 'tok-meta'],
      ['<\\/?[A-Za-z][\\w:.-]*', 'tok-tag'],
      ['\\/?>', 'tok-tag'],
      ['[A-Za-z_:][\\w:.-]*(?=\\s*=)', 'tok-attr'],
      ['"(?:\\\\.|[^"\\\\\\n])*"', 'tok-str'],
      ["'(?:\\\\.|[^'\\\\\\n])*'", 'tok-str'],
      ['&[A-Za-z#][A-Za-z0-9]{1,12};', 'tok-num']
    ],
    css: [
      ['\\/\\*[\\s\\S]*?(?:\\*\\/|$)', 'tok-com'],
      ['"(?:\\\\.|[^"\\\\\\n])*"', 'tok-str'],
      ["'(?:\\\\.|[^'\\\\\\n])*'", 'tok-str'],
      ['@[A-Za-z-]+', 'tok-meta'],
      ['[-A-Za-z]+(?=\\s*:)', 'tok-key'],
      ['#[0-9a-fA-F]{3,8}\\b', 'tok-num'],
      ['\\b\\d+(?:\\.\\d+)?(?:px|em|rem|%|vh|vw|vmin|vmax|s|ms|deg|fr|pt)?\\b', 'tok-num'],
      ['[A-Za-z-]+(?=\\()', 'tok-fn']
    ],
    markdown: [
      ['^ {0,3}(?:```|~~~)[^\\n]*', 'tok-meta'],
      ['^ {0,3}#{1,6}[ \\t]+[^\\n]*', 'tok-key'],
      ['^ {0,3}>[^\\n]*', 'tok-com'],
      ['^ {0,3}(?:[-*+]|\\d+[.)])[ \\t]+', 'tok-meta'],
      ['`[^`\\n]+`', 'tok-str'],
      ['\\*\\*[^*\\n]+\\*\\*|__[^_\\n]+__', 'tok-key'],
      ['\\[[^\\]\\n]*\\]\\([^)\\n]*\\)', 'tok-str'],
      ['<[^>\\n]+>', 'tok-tag']
    ],
    yaml: [
      ['^[ \\t]*(?:-[ \\t]+)?[A-Za-z0-9_./-]+(?=\\s*:)', 'tok-key'],
      ['^[ \\t]*-[ \\t]+', 'tok-meta'],
      ['&[A-Za-z0-9_-]+|\\*[A-Za-z0-9_-]+', 'tok-var'],
      ['\\b(?:true|false|null|yes|no|on|off)\\b', 'tok-key']
    ],
    toml: [
      ['^[ \\t]*\\[\\[?[^\\]\\n]+\\]\\]?', 'tok-key'],
      ['^[ \\t]*[A-Za-z0-9_.-]+(?=\\s*=)', 'tok-key'],
)HTML"
R"HTML(      ['\\b(?:true|false)\\b', 'tok-key'],
      ['\\d{4}-\\d{2}-\\d{2}(?:[T ][\\d:.+-]+)?', 'tok-num']
    ],
    dockerfile: [
      ['^[ \\t]*(?:FROM|RUN|CMD|LABEL|MAINTAINER|EXPOSE|ENV|ADD|COPY|ENTRYPOINT|VOLUME|USER|WORKDIR|ARG|ONBUILD|STOPSIGNAL|HEALTHCHECK|SHELL|AS)\\b', 'tok-key'],
      ['\\$\\{[^}\\n]+\\}|\\$[A-Za-z_][A-Za-z0-9_]*', 'tok-var']
    ],
    makefile: [
      ['^[^\\s:#=][^:=#\\n]*(?=:)', 'tok-fn'],
      ['^[ \\t]*[A-Za-z_][A-Za-z0-9_]*[ \\t]*(?=[:+?]?=)', 'tok-key'],
      ['\\$\\([^)\\n]+\\)|\\$\\{[^}\\n]+\\}|\\$[@<^?*]', 'tok-var'],
      ['^[ \\t]*(?:include|-include|sinclude|define|endef|ifeq|ifneq|ifdef|ifndef|else|endif|export|unexport|override|private|vpath)\\b', 'tok-meta']
    ],
    ini: [
      ['^[ \\t]*\\[[^\\]\\n]+\\]', 'tok-key'],
      ['^[ \\t]*[A-Za-z0-9_.-]+(?=\\s*[=:])', 'tok-key'],
      ['\\b(?:true|false|yes|no|on|off)\\b', 'tok-key']
    ],
    rust: [
      ['#!?\\[[^\\]\\n]*\\]', 'tok-meta']
    ],
    php: [
      ['<\\?php|\\?>', 'tok-meta'],
      ['\\$[A-Za-z_][A-Za-z0-9_]*', 'tok-var']
    ],
    ruby: [
      ['@@?[A-Za-z_][A-Za-z0-9_]*', 'tok-var'],
      [':[A-Za-z_][A-Za-z0-9_]*[?!]?', 'tok-meta']
    ],
    lua: [
      ['\\[\\[[\\s\\S]*?(?:\\]\\]|$)', 'tok-str']
    ],
    bash: [
      ['\\$\\{[^}\\n]+\\}|\\$[A-Za-z_][A-Za-z0-9_]*|\\$[0-9@*#?$!-]', 'tok-var']
    ]
  };

  function rulesFor(cfg) {
    if (cfg.plain) return null;
    const r = [];
    if (cfg.special && SPECIAL[cfg.special]) r.push(...SPECIAL[cfg.special]);
    if (cfg.block) r.push(['\\/\\*[\\s\\S]*?(?:\\*\\/|$)', 'tok-com']);
    if (cfg.luaBlock) r.push(['--\\[\\[[\\s\\S]*?(?:\\]\\]|$)', 'tok-com']);
    if (cfg.line) {
      const lines = Array.isArray(cfg.line) ? cfg.line : [cfg.line];
      r.push(['(?:' + lines.map(escRe).join('|') + ')[^\\n]*', 'tok-com']);
    }
    if (cfg.at) r.push(['^[ \\t]*@[A-Za-z_][\\w.]*', 'tok-meta']);
    if (cfg.triple) {
      r.push(['[rRbBuUfF]{0,2}"""[\\s\\S]*?(?:"""|$)', 'tok-str']);
      r.push(["[rRbBuUfF]{0,2}'''[\\s\\S]*?(?:'''|$)", 'tok-str']);
    }
    if (cfg.verbatim) r.push(['@?"(?:""|\\\\.|[^"\\\\\\n])*"', 'tok-str']);
    r.push(['"(?:\\\\.|[^"\\\\\\n])*"', 'tok-str']);
    r.push(["'(?:\\\\.|[^'\\\\\\n])*'", 'tok-str']);
    if (cfg.template) r.push(['`(?:\\\\[\\s\\S]|[^`\\\\])*`', 'tok-str']);
    else if (cfg.backtick) r.push(['`(?:\\\\.|[^`\\\\\\n])*`', 'tok-str']);
    r.push(['\\b(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\\d[\\d_]*(?:\\.[\\d_]+)?(?:[eE][+-]?[\\d_]+)?)[uUlLfFdDmMnN]*\\b', 'tok-num']);
    if (cfg.kw) r.push(['\\b(?:' + cfg.kw.trim().split(/\s+/).join('|') + ')\\b', 'tok-key']);
    if (cfg.types) r.push(['\\b(?:' + cfg.types.trim().split(/\s+/).join('|') + ')\\b', 'tok-type']);
    if (cfg.fn !== false) r.push(['\\b[A-Za-z_$][\\w$]*(?=\\s*\\()', 'tok-fn']);
    return r;
  }

  const reCache = new Map();

  function highlight(code, tag) {
    const src = String(code == null ? '' : code);
    const id = normLang(tag);
    const cfg = LANGS[id] || LANGS.generic;
    if (cfg.plain || !src) return esc(src);
    let compiled = reCache.get(id || 'generic');
    if (compiled === undefined) {
      const rules = rulesFor(cfg);
      compiled = {
        rules: rules.map(x => x[1]),
        re: new RegExp(rules.map((x, i) => '(?<g' + i + '>' + x[0] + ')').join('|'), cfg.ci ? 'gmi' : 'gm')
      };
      reCache.set(id || 'generic', compiled);
    }
    const re = compiled.re;
    re.lastIndex = 0;
    let out = '', last = 0, m;
    while ((m = re.exec(src))) {
      if (!m[0]) { re.lastIndex++; continue; }
      out += esc(src.slice(last, m.index));
      let cls = '';
      for (let i = 0; i < compiled.rules.length; i++) {
        if (m.groups['g' + i] !== undefined) { cls = compiled.rules[i]; break; }
      }
      out += cls ? '<span class="' + cls + '">' + esc(m[0]) + '</span>' : esc(m[0]);
      last = re.lastIndex;
    }
    out += esc(src.slice(last));
    return out;
  }

  /* ----------------------------------------------------------- filenames */

  function sanitizeFilename(name) {
    let n = String(name == null ? '' : name)
      .replace(/[\u0000-\u001f\u007f]/g, '')
      .replace(/[\\/:*?"<>|]/g, '_')
      .replace(/\s+/g, '_')
      .replace(/^[._-]+/, '')
      .slice(0, 64);
    if (!n || n === '.' || n === '..') return 'notes.txt';
    if (!/\.[A-Za-z0-9]{1,8}$/.test(n)) n += '.txt';
    return n;
  }

  const EXT_RE = 'py|c|cc|cpp|cxx|h|hpp|hh|js|mjs|cjs|jsx|ts|tsx|java|cs|rs|go|kt|kts|swift|php|rb|lua|sql|ya?ml|toml|html?|xhtml|svg|css|scss|less|json|sh|bash|zsh|xml|md|txt|ini|conf|cfg|dockerfile';

  function filenameFor(tag, code) {
    const id = normLang(tag);
    const lines = String(code == null ? '' : code).split(/\r?\n/);
    for (let i = 0; i < Math.min(lines.length, 3); i++) {
      const line = lines[i].trim();
      if (!line) continue;
      const cm = /^(?:\/\/+|#+|--+|;+|\/\*+|\*+)[ \t]*(.+?)[ \t]*(?:\*\/)?$/.exec(line);
      if (!cm) continue;
      const text = cm[1].trim();
      if (/^(?:Dockerfile|Makefile)$/i.test(text)) return text;
      const m = new RegExp('([A-Za-z0-9][A-Za-z0-9_.-]*\\.(?:' + EXT_RE + '))\\b', 'i').exec(text);
      if (m) return sanitizeFilename(m[1]);
      break;
    }
    return FILE_NAMES[id] || 'notes.txt';
  }

  /* -------------------------------------------------------------- markdown */

  function inline(raw) {
    const re = /`([^`\n]+)`|\*\*([^*\n]+?)\*\*|__([^_\n]+?)__|\[([^\]\n]{1,500})\]\(([^)\s]{1,2000})\)/g;
    let out = '', last = 0, m;
    while ((m = re.exec(raw))) {
      out += esc(raw.slice(last, m.index));
      if (m[1] !== undefined) {
        out += '<code>' + esc(m[1]) + '</code>';
      } else if (m[2] !== undefined) {
        out += '<b>' + esc(m[2]) + '</b>';
      } else if (m[3] !== undefined) {
        out += '<b>' + esc(m[3]) + '</b>';
      } else if (safeUrl(m[5])) {
        out += '<a href="' + esc(m[5]) + '" target="_blank" rel="noopener noreferrer">' + esc(m[4]) + '</a>';
      } else {
        out += esc(m[0]);
      }
      last = re.lastIndex;
    }
    out += esc(raw.slice(last));
    return out;
  }

  function codeBlock(code, tag) {
    const id = normLang(tag) || 'generic';
    const lang = id === 'generic' ? (cleanTag(tag) || '') : id;
    const label = langLabel(tag);
    const file = filenameFor(tag, code);
    // HTML blocks get a live preview in the right-hand pane.
    const isHtml = /^(html|htm)$/i.test(lang) || /^\s*(?:<!doctype\s+html|<html[\s>])/i.test(code);
    const icoEye = '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z"/><circle cx="12" cy="12" r="3"/></svg>';
    const icoCopy = '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>';
    const icoDl = '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M4 21h16"/></svg>';
    const previewBtn = isHtml
      ? '<button type="button" class="code-btn code-preview pv" title="Preview" aria-label="Preview HTML" aria-expanded="false">' + icoEye + '</button>'
      : '';
    return '<div class="code-block" data-lang="' + esc(lang || 'generic') + '">' +
      '<div class="code-head"><span class="code-lang">' + esc(label) + '</span>' +
      '<span class="code-actions">' +
      previewBtn +
      '<button type="button" class="code-btn code-copy" title="Copy" aria-label="Copy code">' + icoCopy + '</button>' +
      '<button type="button" class="code-btn code-dl" title="Download ' + esc(file) + '" aria-label="Download ' + esc(file) + '">' + icoDl + '</button>' +
      '</span></div>' +
      '<pre><code class="language-' + esc(lang || 'text') + '">' + highlight(code, tag) + '</code></pre></div>\n';
  }

  function md(text) {
    const src = String(text == null ? '' : text).replace(/\r\n?/g, '\n');
    const lines = src.split('\n');
    let out = '', i = 0, list = null;

    function closeList() {
      if (list) { out += '</' + list + '>\n'; list = null; }
    }

    while (i < lines.length) {
      const line = lines[i];
      const fm = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(line);
      if (fm) {
        closeList();
        const fence = fm[1], ch = fence[0], len = fence.length;
        const tag = (fm[2].trim().split(/\s+/)[0] || '');
        const closeRe = new RegExp('^ {0,3}' + escRe(ch) + '{' + len + ',}[ \\t]*$');
        const code = [];
        let j = i + 1, closed = false;
        while (j < lines.length) {
          if (closeRe.test(lines[j])) { closed = true; break; }
          code.push(lines[j]);
          j++;
        }
        out += codeBlock(code.join('\n'), tag);
        i = closed ? j + 1 : j;
        continue;
      }
      if (!line.trim()) {
        closeList();
        out += '\n';
        i++;
        continue;
      }
      const h = /^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$/.exec(line);
      if (h) {
        closeList();
        const n = h[1].length;
        out += '<h' + n + '>' + inline(h[2]) + '</h' + n + '>';
        i++;
        continue;
      }
      const ul = /^ {0,3}[-*+][ \t]+(.+)$/.exec(line);
      const ol = /^ {0,3}\d{1,9}[.)][ \t]+(.+)$/.exec(line);
      if (ul || ol) {
        const want = ul ? 'ul' : 'ol';
        if (list !== want) { closeList(); out += '<' + want + '>\n'; list = want; }
        out += '<li>' + inline((ul || ol)[1]) + '</li>\n';
        i++;
        continue;
      }
      closeList();
      out += inline(line) + '\n';
      i++;
    }
    closeList();
    return out;
  }

  /* --------------------------------------------------- copy / download UI */

  function legacyCopy(text) {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.top = '-1000px';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      ta.setSelectionRange(0, ta.value.length);
      const ok = document.execCommand('copy');
      ta.remove();
      return ok;
    } catch (e) {
      return false;
    }
  }

  function copyText(text) {
    const body = String(text == null ? '' : text);
    if (typeof navigator !== 'undefined' && navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(body).then(function () { return true; }, function () { return legacyCopy(body); });
    }
    return Promise.resolve(legacyCopy(body));
  }

  function downloadCode(code, filename, mime) {
    const body = String(code == null ? '' : code);
    const blob = new Blob([body], { type: mime || 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = sanitizeFilename(filename);
    a.rel = 'noopener';
    a.style.display = 'none';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1500);
  }

  function previewClose() {
    const pane = document.getElementById('previewPane');
    if (!pane || pane.hidden) return;
    pane.hidden = true;
    document.body.classList.remove('preview-open');
    const sp = document.getElementById('previewSplitter');
    if (sp) sp.hidden = true;
    const side = document.querySelector('.side');
    if (side && pane.__sideWasOpen) {
      side.classList.remove('collapsed');
      pane.__sideWasOpen = false;
    }
  }

  function previewOpen(code) {
    const pane = document.getElementById('previewPane');
    const frame = document.getElementById('previewFrame');
    if (!pane || !frame) return;
)HTML"
R"HTML(    // sandbox without allow-same-origin: the page cannot touch this origin,
    // its storage or the API; allow-scripts is enough for CDN libraries.
    pane.__code = code;
    frame.srcdoc = code;
    pane.hidden = false;
    document.body.classList.add('preview-open');
    const sp = document.getElementById('previewSplitter');
    if (sp) sp.hidden = false;
    const side = document.querySelector('.side');
    if (side && !side.classList.contains('collapsed')) {
      side.classList.add('collapsed');
      pane.__sideWasOpen = true;
    }
  }

  function bindCodeActions(doc) {
    if (!doc || doc.__aulCodeActions) return;
    doc.__aulCodeActions = true;
    doc.addEventListener('click', function (e) {
      const target = e.target && e.target.closest ? e.target.closest('.code-copy,.code-dl,.code-preview') : null;
      if (!target) return;
      const block = target.closest('.code-block');
      const codeEl = block && block.querySelector('code');
      if (!codeEl) return;
      const code = codeEl.textContent;
      if (target.classList.contains('code-preview')) {
        const pane = document.getElementById('previewPane');
        if (!pane) return;
        if (!pane.hidden && pane.__code === code) previewClose();
        else previewOpen(code);
        return;
      }
      if (target.classList.contains('code-copy')) {
        copyText(code).then(function (ok) {
          target.classList.toggle('done', !!ok);
          clearTimeout(target.__t);
          target.__t = setTimeout(function () {
            target.classList.remove('done');
          }, 1200);
        });
      } else {
        downloadCode(code, filenameFor(block.getAttribute('data-lang'), code));
      }
    });
  }

  function bindPreviewUI() {
    const btn = document.getElementById('previewClose');
    if (btn) btn.addEventListener('click', previewClose);
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape') previewClose(); });

    // Drag the splitter to resize the preview dock; double-click resets to 50%.
    const sp = document.getElementById('previewSplitter');
    if (!sp || sp.__bound) return;
    sp.__bound = true;
    let drag = null;
    sp.addEventListener('pointerdown', function (e) {
      const pane = document.getElementById('previewPane');
      const app = document.querySelector('.app');
      if (!pane || !app) return;
      drag = {
        x: e.clientX,
        w: pane.getBoundingClientRect().width,
        max: app.getBoundingClientRect().width * 0.85
      };
      sp.classList.add('drag');
      try { sp.setPointerCapture(e.pointerId); } catch (err) {}
      e.preventDefault();
    });
    sp.addEventListener('pointermove', function (e) {
      if (!drag) return;
      const pane = document.getElementById('previewPane');
      if (!pane) return;
      // clientX and the rect are visual px; the style needs CSS px (page zoom).
      const csW = parseFloat(getComputedStyle(pane).width) || 0;
      const scale = csW > 0 ? (pane.getBoundingClientRect().width / csW) : 1;
      let w = drag.w + (drag.x - e.clientX);
      w = Math.max(320, Math.min(drag.max, w));
      const px = Math.round(w / (scale || 1));
      pane.style.flex = '0 0 ' + px + 'px';
      pane.style.width = px + 'px';
      pane.style.maxWidth = px + 'px';
    });
    function endDrag() {
      drag = null;
      sp.classList.remove('drag');
    }
    sp.addEventListener('pointerup', endDrag);
    sp.addEventListener('pointercancel', endDrag);
    sp.addEventListener('dblclick', function () {
      const pane = document.getElementById('previewPane');
      if (!pane) return;
      pane.style.flex = '';
      pane.style.width = '';
      pane.style.maxWidth = '';
    });
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', function () {
        bindCodeActions(document);
        bindPreviewUI();
      });
    } else {
      bindCodeActions(document);
      bindPreviewUI();
    }
  }

  /* ---------------------------------------------------------------- export */

  const api = {
    esc: esc,
    safeUrl: safeUrl,
    md: md,
    highlight: highlight,
    codeBlock: codeBlock,
    filenameFor: filenameFor,
    sanitizeFilename: sanitizeFilename,
    langLabel: langLabel,
    normLang: normLang,
    copyText: copyText,
    downloadCode: downloadCode,
    bindCodeActions: bindCodeActions
  };
  global.AulRender = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);

</script>
<script>
/* Per-conversation workspace sandbox for model file tools.
 *
 * Every model path is relative to chats/<conversation id>/. The mapping is
 * pure and side-effect free so it can be tested with node (tests/web).
 * The server still validates the final relative path with ws_abs(); this
 * module only decides *which* sandbox folder a tool call refers to.
 */
(function (root) {
  'use strict';
  const ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;

  function convDir(convId) {
    const id = String(convId == null ? '' : convId);
    if (!ID_RE.test(id)) throw new Error('invalid conversation id');
    return 'chats/' + id;
  }

  // Preview routing for the workspace pane.
  function kind(path) {
    const m = String(path).match(/\.([A-Za-z0-9]+)$/);
    const ext = m ? m[1].toLowerCase() : '';
    if (ext === 'html' || ext === 'htm') return 'html';
    if (['png', 'jpg', 'jpeg', 'gif', 'webp', 'svg', 'ico', 'bmp'].includes(ext)) return 'image';
    if (['txt', 'md', 'markdown', 'json', 'js', 'mjs', 'css', 'xml', 'yaml', 'yml', 'toml',
         'ini', 'cfg', 'c', 'cc', 'cpp', 'h', 'hpp', 'cs', 'rs', 'go', 'py', 'sh', 'bat',
         'ps1', 'csv', 'sql', 'ts', 'tsx', 'jsx', 'vue', 'lua', 'rb', 'php', 'swift', 'kt',
         'java', 'log'].includes(ext)) return 'text';
    return 'binary';
  }

  // Resolve a model-supplied path inside the conversation folder.
  // Models often emit absolute paths, ".." or the sandbox prefix itself, so
  // the path is sanitised instead of rejected: separators are normalised, a
  // drive letter and leading slashes are stripped, "." and ".." segments are
  // dropped (a ".." can never escape), and repeated "chats/<id>/" or
  // "workspace/" prefixes are collapsed. The result always stays under
  // chats/<id>/.
  function resolve(convId, p) {
    const base = convDir(convId);
    let s = (p == null ? '' : String(p)).trim().replace(/\\/g, '/');
    s = s.replace(/^[A-Za-z]:/, '');      // drive-absolute -> sandbox-relative
    s = s.replace(/^\/+/, '');            // leading "/" can never escape
    const segs = [];
    for (const seg of s.split('/')) {
      if (!seg || seg === '.') continue;
      if (seg === '..') continue;         // drop, never pop/escape
      segs.push(seg);
    }
    s = segs.join('/');
    // Collapse repeated sandbox prefixes until none remain.
    for (;;) {
      if (s === base) { s = ''; break; }
      if (s.startsWith(base + '/')) { s = s.slice(base.length + 1); continue; }
      if (s.startsWith('workspace/')) { s = s.slice('workspace/'.length); continue; }
      break;
    }
    return s ? base + '/' + s : base;
  }

  root.AulWs = { convDir: convDir, resolve: resolve, kind: kind };
})(typeof window !== 'undefined' ? window : globalThis);

</script>
<script>
/* Agent-loop policy for the web UI tool loop.
 *
 * The decisions (round budget, no-progress guard, retry/dedupe, workspace
 * verification, context trimming, scratchpad formatting) live here as pure
 * functions so they can be tested with node (tests/web/agent_loop_test.mjs).
 * app.js wires them to the network and the DOM.
 */
(function (root) {
  'use strict';

  // Fixed safety cap, deliberately not a user setting.
  const ROUND_BUDGET = 12;
  // How many times an empty workspace may push the loop back to the model.
  const VERIFY_ROUNDS = 2;
  // Agent scratchpad (chats/<id>/.agent/PLAN.md). One switch to disable it.
  const PLAN_ENABLED = true;
  const PLAN_TAIL = 15;
  // Context assembly: trim tool results once msgs exceed this share of ctx.
  const CONTEXT_TRIM_RATIO = 0.6;
  const KEEP_TOOL_RESULTS = 2;
  // Rough browser-side estimate; no tokenizer is shipped with the UI.
  const CHARS_PER_TOKEN = 4;

  // Canonical argument text: JSON is key-sorted and whitespace collapsed so
  // semantically identical calls share one fingerprint.
  function normArgs(args) {
    let v = args;
    if (typeof v === 'string') {
      try { v = JSON.parse(v); } catch { return String(args).replace(/\s+/g, ' ').trim(); }
    }
    const walk = (x) => {
      if (Array.isArray(x)) return x.map(walk);
      if (x && typeof x === 'object') {
        const o = {};
        for (const k of Object.keys(x).sort()) o[k] = walk(x[k]);
        return o;
      }
      return x;
    };
    try { return JSON.stringify(walk(v)); } catch { return String(args); }
  }

  function fingerprint(name, args, status) {
    return String(name || 'tool') + '|' + normArgs(args) + '|' + (status === 'error' ? 'error' : 'ok');
  }

  // One decision point of the tool loop.
  // state: { noCall, round, budget, wantsFiles, wroteThisTurn, workspaceHasFile,
  //          verifyRounds, maxVerify, fingerprint, lastFingerprint, status, lastStatus }
  // -> 'continue' | 'retry' | 'verify' | 'finish' | 'stop-no-progress'
  function agentNextAction(state) {
    const s = state || {};
    const budget = s.budget == null ? ROUND_BUDGET : s.budget;
    const round = Number(s.round) || 0;
    const verifyRounds = Number(s.verifyRounds) || 0;
    const maxVerify = s.maxVerify == null ? VERIFY_ROUNDS : s.maxVerify;
    const status = s.status === 'error' ? 'error' : 'ok';
    const lastStatus = s.lastStatus === 'error' ? 'error' : 'ok';
    // Same call, same failure, twice in a row: a third attempt cannot help.
    if (s.fingerprint && s.fingerprint === s.lastFingerprint && status === 'error' && lastStatus === 'error')
      return 'stop-no-progress';
    if (s.noCall) {
      // A file request is not done until the workspace actually holds output.
      if (s.wantsFiles && !s.wroteThisTurn && !s.workspaceHasFile && verifyRounds < maxVerify)
        return 'verify';
      return 'finish';
    }
    if (round >= budget) return 'finish';
    if (status === 'error') return 'retry';
    return 'continue';
  }

  // Token estimate of the request messages (content only, chars/4).
  function estimateTokens(msgs) {
    let n = 0;
    for (const m of msgs || []) {
      const c = m && m.content;
      if (typeof c === 'string') n += c.length;
      else if (Array.isArray(c)) for (const p of c) n += (p && p.text ? p.text.length : 0);
    }
    return Math.ceil(n / CHARS_PER_TOKEN);
  }

  // Context assembly: when the transcript exceeds ~60% of the budget, replace
  // old tool results with the condensed summary stored on the message object
  // (never a new model call). System messages, the last user message and the
  // last 2 tool results are never touched; nothing is dropped.
  function trimMessages(msgs, opts) {
    const o = opts || {};
    const budget = Number(o.budget) > 0 ? Number(o.budget) : 32768;
    const ratio = Number(o.ratio) > 0 ? Number(o.ratio) : CONTEXT_TRIM_RATIO;
    const keep = o.keepToolResults == null ? KEEP_TOOL_RESULTS : Number(o.keepToolResults);
    const list = msgs || [];
    if (estimateTokens(list) <= budget * ratio) return 0;
    const toolIdx = [];
    for (let i = 0; i < list.length; i++) if (list[i] && list[i].role === 'tool') toolIdx.push(i);
    const protectedIdx = new Set(toolIdx.slice(-keep));
    let replaced = 0;
    for (const i of toolIdx) {
      if (protectedIdx.has(i)) continue;
      const m = list[i];
      if (typeof m.condensed !== 'string' || !m.condensed || m.condensed === m.content) continue;
      if (m.condensed.length < String(m.content || '').length) { m.content = m.condensed; replaced++; }
    }
    return replaced;
  }

)HTML"
R"HTML(  // Scratchpad -------------------------------------------------------------
  function planHeader(request) {
    return '# Agent plan\n\nRequest:\n' + String(request || '').slice(0, 2000) + '\n\nRounds:\n';
  }
  function planLine(round, tools, status) {
    const names = Array.isArray(tools) ? tools.join(', ') : String(tools || 'tool');
    return 'round ' + (Number(round) || 0) + ': tool ' + names + ' -> ' + (status === 'error' ? 'error' : 'ok');
  }
  function planTail(text, lines) {
    const n = Number(lines) > 0 ? Number(lines) : PLAN_TAIL;
    const all = String(text || '').replace(/\r\n/g, '\n').split('\n').filter(l => l.length > 0);
    return all.slice(-n).join('\n');
  }

  // Workspace verification -------------------------------------------------
  const FILE_RE = /[\w./\\-]+\.(?:html?|css|js|mjs|ts|tsx|jsx|py|json|md|txt|c|cc|cpp|h|hpp|cs|rs|go|sh|bat|ps1|xml|yaml|yml|svg|sql|lua|rb|php|vue)/gi;
  function requestedFiles(text) {
    const out = [];
    const seen = new Set();
    for (const f of String(text || '').match(FILE_RE) || []) {
      const p = f.replace(/\\/g, '/').replace(/^\.\//, '');
      const k = p.toLowerCase();
      if (seen.has(k)) continue;
      seen.add(k);
      out.push(p);
    }
    return out;
  }
  // entries: [{path, dir}] from /api/ws/list (relative to the workspace root).
  // convDir is chats/<id>; .agent/ holds the agent's own scratchpad and never
  // counts as the requested output.
  function verifyWorkspace(opts) {
    const o = opts || {};
    const convDir = String(o.convDir || '');
    const requested = Array.isArray(o.requested) ? o.requested : [];
    const entries = Array.isArray(o.entries) ? o.entries : [];
    const files = entries
      .filter(e => e && !e.dir && typeof e.path === 'string')
      .map(e => e.path)
      .filter(p => !(convDir && p.startsWith(convDir + '/.agent/')));
    if (o.wroteThisTurn) return { ok: true, written: true, found: requested.slice(), missing: [] };
    const found = [], missing = [];
    for (const r of requested) {
      const want = (convDir ? convDir + '/' + r : r).toLowerCase();
      const base = r.toLowerCase().split('/').pop();
      const hit = files.find(f => f.toLowerCase() === want || f.toLowerCase().split('/').pop() === base);
      if (hit) found.push(r); else missing.push(r);
    }
    if (requested.length && !missing.length) return { ok: true, written: false, found, missing };
    if (!requested.length && files.length) return { ok: true, written: false, found, missing };
    return { ok: false, written: false, found, missing };
  }

  root.AulAgent = {
    ROUND_BUDGET, VERIFY_ROUNDS, PLAN_ENABLED, PLAN_TAIL, CONTEXT_TRIM_RATIO, KEEP_TOOL_RESULTS,
    normArgs, fingerprint, agentNextAction, estimateTokens, trimMessages,
    planHeader, planLine, planTail, requestedFiles, verifyWorkspace
  };
})(typeof window !== 'undefined' ? window : globalThis);

</script>
<script>
/* aultrai web client — plain JS, no build step. */
(() => {
  'use strict';

  const $ = (s) => document.querySelector(s);
  const plePathInput = $('#plePathInput');
  const pickPle = $('#pickPle');
  const LS_CHATS = 'aultrai_web_chats_v1';
  const LS_SET = 'aultrai_web_settings_v1';

  const DEFAULTS = {
    api: (location.protocol === 'http:' || location.protocol === 'https:')
      ? location.origin
      : 'http://127.0.0.1:8080',
    temp: 0.7, topk: 40, topp: 0.9, maxtok: 50000, ctx: 65536,
    weightsRam: 100,
    mtp: true, mtpN: 1,
    nothink: false, samplingAuto: true, raw: false, lang: 'en', anim: true, theme: 'auto',
    modelsDir: '',
    searchEngine: 'ddg', searxngUrl: '', searchCustomUrl: '', screenshot: false,
    tools: { fetch: true, search: true, time: true, files: true, on: true }
  };

  const I18N = {
    en: {
      new: 'New conversation', ph: 'Type a message…   Enter = send, Shift+Enter = new line',
      send: 'Send', stop: 'Stop', attach: 'Attach', thinking: 'Reasoning',
      samplingAuto: 'Use model sampling defaults',
      emptyTitle: 'How can I help?', emptySub: 'The local model runs on this machine.<br>Type a task or attach an image.',
      settings: 'Settings', settingsNote: 'Everything is stored locally in this browser.',
      api: 'API server', model: 'model', load: 'Load model', reset: 'Reset defaults', save: 'Save',
      attachNote: 'Text files are sent as text (up to 128 KB each, 256 KB total). Images are sent only with a vision model; otherwise they are not sent. Other files: name and size only.', noReq: 'no requests yet', generating: 'generating…',
      newTitle: 'New conversation', serverDown: 'server offline', loadError: 'Could not load the model:', anim: 'Animated background', dark: 'Dark theme',
      themeLight: 'Light theme', themeDark: 'Dark theme', themeAuto: 'Standard (system theme)',
      search: 'Search conversations…', pin: 'Pin to top', unpin: 'Unpin', del: 'Delete conversation',
      delConfirm: 'Click again to delete', noResults: 'No matching conversations',
      modelsShort: 'Models', modelsTitle: 'Models',
      workspace: 'Workspace', mcp: 'MCP',
      modelsNote: 'Pick a GGUF file on this machine and load it into the engine.',
      modelsDir: 'Models folder', scan: 'Scan', refresh: 'Refresh',
      modelPath: 'Absolute path (fallback)', loadPath: 'Load',
      plePath: 'N-gram/PLE shard (optional, --ple)', openPleFile: 'Open',
      pleHint: 'For split Qwen4 GGUFs, also pick the n-gram shard. Without it the model will not load.',
      openModelFile: 'Open model file…', advanced: 'Advanced: scan a folder',
      addFile: 'Add file', addFilePath: 'Model file path', browse: 'Browse',
      browseUp: 'Up', browseClose: 'Close', browseEmpty: 'No subfolders or .gguf files here.',
      browseError: 'Browse failed:',
      draftPath: 'Draft model (optional)',
      draftHint: 'DSpark draft GGUF for speculative decoding.',
      draftAttached: 'attached; used by speculative decoding when enabled',
      pickFailed: 'Could not open the file dialog:',
      needServedUi: 'Open the engine-served UI (http://127.0.0.1:8080/), not file://',
      pathRequired: 'Enter an absolute model path first.',
      firstRunNote: 'First run: open one GGUF file. No folder setup is required.',
      qwenNote: 'Architecture qwen4exp is supported. The ISTA-DASLab repo ships split GGUFs (IQ2_S ~12.5 GB, IQ3_XXS ~14.5 GB); pick the model file and pass the n-gram/PLE shard (--ple). No auto-download; MTP speculative decoding is on by default and context is limited by memory - run --info first.',
      openLink: 'Open',
      amdOnly: 'Vulkan compute is AMD (RADV) only; NVIDIA is not supported.',
      manageModels: 'Manage models',
      toolTempNote: 'Tool calls use temperature up to 0.3 for reliability; chat answers keep your setting.',
      tools: 'Tools', toolsToggleTip: 'Send tool definitions with the request (off = shorter prompt, faster on big models)',
      maxtokGtCtx: 'Requested max tokens exceeds the server context — the server clamps it to the available room.',
      ctxNearLimit: 'Context is approaching the limit - what next?', ctxGrow: 'Increase context', ctxCompact: 'Compact context',
      searchEngine: 'Search engine', searxngUrl: 'SearXNG base URL', searchCustomUrl: 'Custom search URL template ({query})',
      screenshot: 'screenshot', screenshotNote: 'Captures your screen. The model receives only the file path, not the image.',
      loadingModel: 'Loading model', modelReady: 'Model loaded', loadFailed: 'Load failed:',
      modelBusy: 'Model is loading — chat unlocks when it is ready.',
      retry: 'Retry', emptyResponse: 'The model returned an empty answer. Please retry.',
      noModels: 'No .gguf files found in this folder. Point the folder above at your models.',
      active: 'active', unsupported: 'unsupported',
      connectTitle: 'Use it from your editor',
      connectNote: 'OpenAI-compatible API. No API key required. From another device use this PC LAN IP instead of 127.0.0.1.',
      baseUrl: 'Base URL', modelId: 'Model', apiKey: 'API key', context: 'Context',
      ctxNote: 'Move the slider, then Apply to reload with the new KV cache.',
      apply: 'Apply',
      weightsRam: 'Weights in RAM',
      weightsRamNote: 'Rest is streamed from disk. Changing reloads the model.',
      copy: 'Copy', copied: 'Copied',
      apiChipTitle: 'OpenAI-compatible base URL – click to copy',
      snippetContinue: 'Continue (VS Code / JetBrains)',
      snippetCline: 'Cline / Roo Code / OpenAI-compatible',
      snippetCurl: 'cURL / OpenAI SDK',
      phaseRead: 'Reading the GGUF header...', phaseWeights: 'Repacking weights to GPU layouts...',
      phaseGraphs: 'Building Vulkan graphs...', phaseWarm: 'Warming up...', phaseAlmost: 'Almost there...',
      seconds: 's',
      loadingBanner: 'Loading'
    },
    sk: {
      samplingAuto: 'Pouzit predvolene vzorkovanie modelu',
      new: 'Nová konverzácia', ph: 'Napíš správu…   Enter = odoslať, Shift+Enter = nový riadok',
      send: 'Poslať', stop: 'Stop', attach: 'Príloha', thinking: 'Rozmýšľanie',
      emptyTitle: 'Ako ti môžem pomôcť?', emptySub: 'Lokálny model beží priamo na tomto stroji.<br>Napíš zadanie alebo prilož obrázok.',
      settings: 'Nastavenia', settingsNote: 'Všetko sa ukladá lokálne v tomto prehliadači.',
      samplingAuto: 'Použiť predvolené vzorkovanie modelu',
      api: 'API server', model: 'model', load: 'Načítať model', reset: 'Obnoviť predvolené', save: 'Uložiť',
      attachNote: 'Textové súbory sa odosielajú ako text (max 128 KB na súbor, 256 KB spolu). Obrázky sa odosielajú len s vision modelom; inak sa neodošlú. Iné súbory: len názov a veľkosť.', noReq: 'zatiaľ 0 požiadaviek', generating: 'generuje sa…',
      newTitle: 'Nová konverzácia', serverDown: 'server nedostupný', loadError: 'Model sa nepodarilo načítať:', anim: 'Animované pozadie', dark: 'Tmavá téma',
      themeLight: 'Svetlá téma', themeDark: 'Tmavá téma', themeAuto: 'Štandard (podľa systému)',
      search: 'Hľadať v konverzáciách…', pin: 'Pripnúť na vrch', unpin: 'Odopnúť', del: 'Zmazať konverzáciu',
      delConfirm: 'Klikni znova pre zmazanie', noResults: 'Žiadne zodpovedajúce konverzácie',
      modelsShort: 'Modely', modelsTitle: 'Modely',
      workspace: 'Pracovný priestor', mcp: 'MCP',
      modelsNote: 'Vyber GGUF súbor na tomto počítači a načítaj ho do enginu.',
      modelsDir: 'Priečinok s modelmi', scan: 'Skenovať', refresh: 'Obnoviť',
      modelPath: 'Absolútna cesta (záložná možnosť)', loadPath: 'Načítať',
      plePath: 'N-gram/PLE shard (voliteľné, --ple)', openPleFile: 'Otvoriť',
      pleHint: 'Pri delených Qwen4 GGUF súboroch vyber aj n-gram shard. Bez neho sa model nenačíta.',
      openModelFile: 'Otvoriť model…', advanced: 'Pokročilé: skenovať priečinok',
      addFile: 'Pridať súbor', addFilePath: 'Cesta k modelu', browse: 'Prehliadať',
      browseUp: 'Vyššie', browseClose: 'Zavrieť', browseEmpty: 'Žiadne podpriečinky ani .gguf súbory.',
      browseError: 'Prehliadanie zlyhalo:',
      draftPath: 'Draft model (voliteľné)',
      draftHint: 'DSpark draft GGUF pre špekulatívne dekódovanie.',
      draftAttached: 'priložený; použije sa pri špekulatívnom dekódovaní, keď je zapnuté',
      pickFailed: 'Nepodarilo sa otvoriť dialóg súboru:',
      needServedUi: 'Otvor UI z enginu (http://127.0.0.1:8080/), nie file://',
      pathRequired: 'Najprv zadaj absolútnu cestu k modelu.',
      firstRunNote: 'Prvé spustenie: otvor jeden GGUF súbor. Nastavenie priečinka nie je potrebné.',
      qwenNote: 'Architektúra qwen4exp je podporovaná. Repo ISTA-DASLab ponúka delené GGUF súbory (IQ2_S ~12,5 GB, IQ3_XXS ~14,5 GB); vyber model a k nemu n-gram/PLE shard (--ple). Bez automatického sťahovania; MTP špekulatívne dekódovanie je pri tomto modeli predvolene zapnuté a kontext je limitovaný pamäťou — najprv spusti --info.',
      openLink: 'Otvoriť',
      amdOnly: 'Vulkan compute je len pre AMD (RADV); NVIDIA nie je podporovaná.',
      manageModels: 'Spravovať modely',
)HTML"
R"HTML(      tools: 'Nástroje', toolsToggleTip: 'Posielať modelu definície nástrojov (vypnuté = kratší prompt, rýchlejšie na veľkých modeloch)',
      toolTempNote: 'Volania nástrojov používajú teplotu najviac 0,3 kvôli spoľahlivosti; odpovede v chate si zachovajú tvoje nastavenie.',
      maxtokGtCtx: 'Požadované max tokeny presahujú kontext servera — server ich obmedzí na dostupné miesto.',
      ctxNearLimit: 'Kontext sa blíži k limitu — čo ďalej?', ctxGrow: 'Zvýšiť kontext', ctxCompact: 'Kompaktovať kontext',
      searchEngine: 'Vyhľadávač', searxngUrl: 'Základná URL SearXNG', searchCustomUrl: 'Vlastná šablóna URL vyhľadávania ({query})',
      screenshot: 'snímka obrazovky', screenshotNote: 'Zachytí vašu obrazovku. Model dostane iba cestu k súboru, nie obrázok.',
      loadingModel: 'Načítavam model', modelReady: 'Model načítaný', loadFailed: 'Načítanie zlyhalo:',
      modelBusy: 'Model sa načítava — chat sa odomkne, keď bude pripravený.',
      retry: 'Skúsiť znova', emptyResponse: 'Model vrátil prázdnu odpoveď. Skús to znova.',
      noModels: 'V tomto priečinku nie sú žiadne .gguf súbory. Nastav priečinok s modelmi vyššie.',
      active: 'aktívny', unsupported: 'nepodporovaný',
      connectTitle: 'Použitie z editora',
      connectNote: 'OpenAI-kompatibilné API. API kľúč nie je potrebný. Z iného zariadenia použi LAN IP tohto PC namiesto 127.0.0.1.',
      baseUrl: 'Základná URL', modelId: 'Model', apiKey: 'API kľúč', context: 'Kontext',
      ctxNote: 'Posuň slider a potom Použiť na reload s novou KV cache.',
      apply: 'Použiť',
      weightsRam: 'Váhy v RAM',
      weightsRamNote: 'Zvyšok sa streamuje z disku. Zmena znovu načíta model.',
      copy: 'Kopírovať', copied: 'Skopírované',
      apiChipTitle: 'OpenAI-kompatibilná základná URL – kliknutím skopíruješ',
      snippetContinue: 'Continue (VS Code / JetBrains)',
      snippetCline: 'Cline / Roo Code / OpenAI-kompatibilné',
      snippetCurl: 'cURL / OpenAI SDK',
      phaseRead: 'Čítam GGUF hlavičku...', phaseWeights: 'Prepackávam váhy do GPU layoutu...',
      phaseGraphs: 'Staviam Vulkan grafy...', phaseWarm: 'Zahrievam...', phaseAlmost: 'Už to bude...',
      seconds: 's',
      loadingBanner: 'Načítavam'
    }
  };
  const L = () => I18N[settings.lang] || I18N.en;

  function applyI18n() {
    const t = L();
    $('#newchat').innerHTML = '<span class="plus">+</span> ' + t.new;
    $('#input').placeholder = t.ph;
    $('#send').innerHTML = t.send + ' <span class="arrow">↗</span>';
    $('#stop').textContent = t.stop;
    $('#attach').textContent = '📎 ' + t.attach;
    document.querySelectorAll('#lang [data-lang]').forEach(b => {
      const on = b.dataset.lang === settings.lang;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    const search = $('#chatSearch');
    if (search) {
      search.placeholder = t.search;
      search.setAttribute('aria-label', t.search);
    }
    const note = document.querySelector('.attach-preview .meta span');
    if (note) note.textContent = t.attachNote;
    document.querySelectorAll('[data-i18n]').forEach(el => {
      const k = el.dataset.i18n;
      if (t[k]) el.textContent = t[k];
    });
    document.querySelectorAll('[data-i18n-title]').forEach(el => {
      const k = el.dataset.i18nTitle;
      if (t[k]) el.title = t[k];
    });
    document.querySelectorAll('[data-i18n-aria]').forEach(el => {
      const k = el.dataset.i18nAria;
      if (t[k]) el.setAttribute('aria-label', t[k]);
    });
    const dn = $('#draftNote');
    if (dn) {
      const dp = $('#draftPath');
      dn.textContent = (dp && dp.value.trim()) ? t.draftAttached : t.draftHint;
    }
    renderApiChip();
    // Panels built after boot (workspace pane, tools dialog) re-label live.
    try { window.dispatchEvent(new CustomEvent('aultrai:lang-changed')); } catch {}
  }

  // Settings migration: v6 gives the thinking model a 5k-token default output
  // budget (512 cut long answers mid-sentence; 8k wasted KV on typical chats).
  // v7 defaulted to direct answers; v12 turns reasoning back ON by default
  // (vendor recommendation) and adds "use model sampling defaults". Per-model
  // reasoning choices are stored separately and override this default.
  // v8: 16k default context; v9: weights-in-RAM slider.
  const SET_VER = 13;
  let storedSet = safeParse(localStorage.getItem(LS_SET), {});
  if ((storedSet.ver || 0) < SET_VER)
    storedSet = { ...storedSet, nothink: false, samplingAuto: true, maxtok: 50000, ctx: 65536, weightsRam: 100, theme: 'auto', anim: true, ver: SET_VER };
  let settings = { ...DEFAULTS, ...storedSet, ver: SET_VER };
  // Older settings have no tools.files flag: the workspace file tools default
  // ON (new in 2.0-alpha) while an explicit stored `false` still wins.
  settings.tools = { ...DEFAULTS.tools, ...(settings.tools || {}) };

  // URL overrides for quick starts and screenshots:
  //   /?api=http://127.0.0.1:8080&lang=sk
  const qs = new URLSearchParams(location.search);
  if (qs.get('api')) settings.api = String(qs.get('api')).replace(/\/+$/, '');
  if (qs.get('lang') === 'sk' || qs.get('lang') === 'en') settings.lang = qs.get('lang');
  let chats = safeParse(localStorage.getItem(LS_CHATS), []);
  // The old embedded UI (served at "/") used aultrai_chats_v2. Import it once
  // so switching to this UI does not lose the conversation list.
  if (!Array.isArray(chats) || !chats.length) {
    const legacy = safeParse(localStorage.getItem('aultrai_chats_v2'), []);
    if (Array.isArray(legacy) && legacy.length) {
      const ok = legacy.filter(c => c && c.id && Array.isArray(c.msgs));
      if (ok.length) {
        chats = ok;
        localStorage.setItem(LS_CHATS, JSON.stringify(chats));
      }
    }
  }
  if (!Array.isArray(chats)) chats = [];
  let active = chats[0] ? chats[0].id : null;
  let attached = [], busy = false, ctrl = null;
  let visionKnown = null; // null = unknown yet; resolved from /v1/models capabilities.vision
  let ctxLimit = 0, modelId = '', modelPath = ''; // 0 = let the server auto-size ctx
  let weightsRamLimit = 0; // 0 = unknown; fall back to settings.weightsRam
  let models = [], modelsDir = '', selectedPath = '';
  let loadInfo = null, loading = false;
  let firstRunChecked = false;
  let lastLoadPath = '';
  // Last paths are persisted for convenience only; nothing is auto-loaded.
  const LS_PATHS = 'aultrai_web_paths_v1';
  const storedPaths = safeParse(localStorage.getItem(LS_PATHS), {});
  let lastModelPath = typeof storedPaths.model === 'string' ? storedPaths.model : '';
  let lastDraftPath = typeof storedPaths.draft === 'string' ? storedPaths.draft : '';
  let browseDir = typeof storedPaths.browse === 'string' ? storedPaths.browse : '';
  let browseTarget = 'model';

  function safeParse(s, d) { try { return JSON.parse(s) || d; } catch { return d; } }
  function uid() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 7); }
  function saveChats() { localStorage.setItem(LS_CHATS, JSON.stringify(chats)); }
  function saveSettings() { localStorage.setItem(LS_SET, JSON.stringify(settings)); }
  // Theme: light / dark / auto (standard = follow the OS preference). The
  // switcher lives in the top bar and applies immediately on click.
  const themeMq = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
  function resolvedTheme() {
    const t = settings.theme || 'light';
    if (t === 'auto') return (themeMq && themeMq.matches) ? 'dark' : 'light';
    return t === 'dark' ? 'dark' : 'light';
  }
  function applyTheme() {
    document.body.classList.toggle('dark', resolvedTheme() === 'dark');
    const cur = settings.theme || 'light';
    document.querySelectorAll('#theme [data-theme]').forEach(b => {
      const on = b.dataset.theme === cur;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }
  document.querySelectorAll('#theme [data-theme]').forEach(b => {
    b.onclick = () => {
      settings.theme = b.dataset.theme;
      saveSettings();
      applyTheme();
    };
  });
  if (themeMq) {
    const onThemeMq = () => { if (settings.theme === 'auto') applyTheme(); };
    if (themeMq.addEventListener) themeMq.addEventListener('change', onThemeMq);
    else if (themeMq.addListener) themeMq.addListener(onThemeMq);
  }
  // The Tools dialog (ext.js) owns the "Files (workspace)" toggle. It writes
  // the same settings key and fires this event; keep the live copy in sync
  // without clobbering other settings the user has not saved yet.
  window.addEventListener('aultrai:settings-changed', () => {
    const s = safeParse(localStorage.getItem(LS_SET), null);
    if (s && s.tools) settings.tools = { ...settings.tools, files: s.tools.files !== false };
  });

  // Per-model reasoning preference (true = thinking on). The wire field stays
  // `nothink`; this map only remembers what the user chose for each model.
  const LS_REASON = 'aultrai_reason_v1';
  let reasonPrefs = safeParse(localStorage.getItem(LS_REASON), {});
  let currentArch = '';
  const THINKING_ARCHS = ['minicpm5_moe', 'qwen4exp', 'qwen3next', 'qwen3', 'qwen3moe',
                          'qwen35', 'lfm2moe', 'inkling2_loop'];
  function thinkingSupported(arch) { return THINKING_ARCHS.includes(arch); }
  function applyReasoningForModel() {
    const key = modelPath || modelId;
    if (!key) return;
    let arch = currentArch;
    if (!arch) {
      const m = models.find(x => x.path === modelPath) || models.find(x => x.name === modelId);
      arch = (m && m.arch) || '';
    }
    if (Object.prototype.hasOwnProperty.call(reasonPrefs, key))
      settings.nothink = !reasonPrefs[key];
    else
      settings.nothink = !thinkingSupported(arch);
    saveSettings();
  }
  function syncSamplingInputs() {
    const auto = $('#samplingAuto').checked;
    for (const id of ['temp', 'topk', 'topp']) {
      const el = $('#' + id);
      if (el) el.disabled = auto;
    }
  }
  function savePaths() {
    try {
      localStorage.setItem(LS_PATHS, JSON.stringify({
        model: ($('#addFilePath') && $('#addFilePath').value || lastModelPath || '').trim(),
        draft: ($('#draftPath') && $('#draftPath').value || lastDraftPath || '').trim(),
        browse: browseDir || ''
      }));
    } catch {}
  }
  function current() { return chats.find(c => c.id === active) || null; }
  // The workspace pane (ws_panel.js) needs the active conversation id without
  // reaching into this closure.
  window.AultraiConv = { id: () => active || '' };

  /* ---------------------------------------------------------------- markdown */
  // web/highlight.js owns escaping, fenced-code rendering, syntax highlighting
  // and the Copy/Download buttons. It is loaded before this file.
  function esc(s) { return AulRender.esc(s); }
  function md(text) { return AulRender.md(text); }

  /* ---------------------------------------------------------------- chats */
  let chatQuery = '';
  let convNotified = null;

  function titleOf(c) {
    const u = c.msgs.find(m => m.role === 'user');
    const t = u ? u.content.replace(/\s+/g, ' ').trim() : '';
    return t.slice(0, 42) || L().newTitle;
  }
  function chatLabel(c) {
    return c.msgs.some(m => m.role === 'user') ? (titleOf(c) || c.title || '') : L().newTitle;
  }
  function newChat() {
    const c = { id: uid(), msgs: [], updated: Date.now(), title: '' };
    chats.unshift(c);
    active = c.id;
    chatQuery = '';
    const search = $('#chatSearch');
    if (search) search.value = '';
    saveChats(); renderList(); renderChat(); $('#input').focus();
  }
  function deleteChat(c) {
    chats = chats.filter(k => k.id !== c.id);
    if (active === c.id) active = chats[0] ? chats[0].id : null;
    saveChats();
    if (!active) newChat(); else { renderList(); renderChat(); }
  }
  function renderList() {
    const box = $('#chats');
    box.innerHTML = '';
    const q = chatQuery.trim().toLowerCase();
)HTML"
R"HTML(    const sorted = [...chats].sort((a, b) => {
      const pa = a.pinned ? 1 : 0, pb = b.pinned ? 1 : 0;
      if (pa !== pb) return pb - pa;          // pinned always on top
      return (b.updated || 0) - (a.updated || 0);
    });
    const shown = q ? sorted.filter(c => chatLabel(c).toLowerCase().includes(q)) : sorted;

    if (!shown.length) {
      if (q) {
        const empty = document.createElement('div');
        empty.className = 'list-empty';
        empty.textContent = L().noResults;
        box.appendChild(empty);
      }
      return;
    }

    for (const c of shown) {
      const row = document.createElement('div');
      row.className = 'item' + (c.id === active ? ' active' : '') + (c.pinned ? ' pinned' : '');

      // Pin on the LEFT (deliberately away from the delete button).
      const pin = document.createElement('button');
      pin.type = 'button';
      pin.className = 'pin' + (c.pinned ? ' on' : '');
      pin.title = c.pinned ? L().unpin : L().pin;
      pin.setAttribute('aria-label', pin.title);
      pin.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3h6l-1 6 3.5 3.5V15H6.5v-2.5L10 9 9 3z"/><path d="M12 15v6"/></svg>';
      pin.onclick = (e) => {
        e.stopPropagation();
        c.pinned = !c.pinned;
        saveChats();
        renderList();
      };

      const t = document.createElement('span');
      t.className = 't';
      t.textContent = chatLabel(c);

      // Delete on the RIGHT: two clicks, so one stray click cannot wipe a chat.
      const x = document.createElement('button');
      x.type = 'button';
      x.className = 'del';
      x.textContent = '×';
      x.title = L().del;
      x.setAttribute('aria-label', L().del);
      x.onclick = (e) => {
        e.stopPropagation();
        if (x.dataset.armed === '1') { deleteChat(c); return; }
        x.dataset.armed = '1';
        x.classList.add('armed');
        x.title = L().delConfirm;
        setTimeout(() => {
          if (!x.isConnected) return;
          x.dataset.armed = '';
          x.classList.remove('armed');
          x.title = L().del;
        }, 2500);
      };

      row.append(pin, t, x);
      row.onclick = () => { active = c.id; renderList(); renderChat(); };
      box.appendChild(row);
    }
  }

  function traceHtml(list) {
    if (!list || !list.length) return '';
    return '<details class="trace" open><summary>' + list.length + ' tool call' + (list.length > 1 ? 's' : '') + '</summary>' +
      list.map(t => '<div class="t-row"><code>' + esc(t.name) + '</code> <span class="args">' + esc(t.args || '') + '</span>' +
        (t.result !== null && t.result !== undefined ? '<pre>' + esc(String(t.result).slice(0, 1500)) + '</pre>' : '<pre>…</pre>') +
        '</div>').join('') + '</details>';
  }

  function turnEl(msg) {
    const turn = document.createElement('div');
    turn.className = 'turn ' + msg.role;
    turn.innerHTML = '<div class="avatar"></div><div class="bubble"><div class="think" style="display:none"><details><summary>' + L().thinking + '</summary><div class="think-body"></div></details><div class="think-resize"></div></div><div class="trace"></div><div class="body"></div><div class="ws-note" hidden></div><div class="typing" hidden><i></i><i></i><i></i></div><div class="chat-error" hidden></div><div class="meta-line"></div></div>';
    turn.querySelector('.avatar').textContent = msg.role === 'user' ? 'Ty' : 'A';
    if (msg.attach && msg.attach.length) {
      const wrap = document.createElement('div');
      wrap.className = 'msg-attach';
      wrap.innerHTML = msg.attach.map(a => {
        const st = attachStatusText(a.status);
        const label = '<span class="file">' + esc(a.name) + (st ? ' — ' + esc(st) : '') + '</span>';
        return a.thumb
          ? '<img src="' + a.thumb + '" alt="" title="' + esc(a.name) + '">' + (st ? label : '')
          : label;
      }).join('');
      const bub = turn.querySelector('.bubble');
      bub.insertBefore(wrap, turn.querySelector('.body'));
    }
    updateTurn(turn, msg);
    return turn;
  }
  function renderChat() {
    const c = current();
    if (convNotified !== active) {
      convNotified = active;
      try { window.dispatchEvent(new CustomEvent('aultrai:conv-changed', { detail: { id: active || '' } })); } catch {}
    }
    const pane = $('#chat');
    pane.innerHTML = '';
    if (!c || !c.msgs.length) {
      pane.innerHTML = '<div class="empty"><div><img class="logo-lg" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxMjggMTI4IiBmaWxsPSJub25lIj4KICA8ZGVmcz4KICAgIDxsaW5lYXJHcmFkaWVudCBpZD0iZzEiIHgxPSIxNiIgeTE9IjExMiIgeDI9IjExMiIgeTI9IjE2IiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+CiAgICAgIDxzdG9wIHN0b3AtY29sb3I9IiMxZDRlZDgiLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIuNTUiIHN0b3AtY29sb3I9IiMwODkxYjIiLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjMDg5MWIyIi8+CiAgICA8L2xpbmVhckdyYWRpZW50PgogICAgPGxpbmVhckdyYWRpZW50IGlkPSJnMiIgeDE9IjQwIiB5MT0iOTYiIHgyPSI5MiIgeTI9IjM2IiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+CiAgICAgIDxzdG9wIHN0b3AtY29sb3I9IiNmZmZmZmYiIHN0b3Atb3BhY2l0eT0iLjk4Ii8+CiAgICAgIDxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2ZmZmZmZiIgc3RvcC1vcGFjaXR5PSIuODIiLz4KICAgIDwvbGluZWFyR3JhZGllbnQ+CiAgPC9kZWZzPgogIDxyZWN0IHg9IjgiIHk9IjgiIHdpZHRoPSIxMTIiIGhlaWdodD0iMTEyIiByeD0iMzAiIGZpbGw9InVybCgjZzEpIi8+CiAgPHBhdGggZD0iTTY0IDMwIEw5MiA5NCBINzkgTDY0IDU3IEw0OSA5NCBIMzYgWiIgZmlsbD0idXJsKCNnMikiLz4KICA8cGF0aCBkPSJNNTQgNzggSDc0IiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1vcGFjaXR5PSIuNTUiIHN0cm9rZS13aWR0aD0iNiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIi8+CiAgPGNpcmNsZSBjeD0iMTAwIiBjeT0iMjgiIHI9IjciIGZpbGw9IiNmZmZmZmYiIGZpbGwtb3BhY2l0eT0iLjkiLz4KPC9zdmc+Cg=="><div class="big">' + L().emptyTitle + '</div><div>' + L().emptySub + '</div></div></div>';
      return;
    }
    for (const m of c.msgs) pane.appendChild(turnEl(m));
    pane.scrollTop = pane.scrollHeight;
  }

  function updateTurn(el, msg) {
    if (!el) return;
    const body = el.querySelector('.body');
    if (body) {
      let text = msg.display !== undefined ? msg.display : (msg.content || '');
      if (!text.includes('```') && /<tool_call>|<function\s*=/i.test(text)) {
        text = '\u26a0\ufe0f The model tried to call a tool, but no tool was executed. Turn off Tools for code tasks and retry.';
      }
      // Streamed deltas are appended as plain text (textContent never parses
      // HTML). The finished turn is re-rendered with the safe markdown renderer.
      if (el.classList.contains('streaming') && msg.role === 'assistant') {
        body.textContent = text;
        body.classList.add('stream-text');
      } else {
        body.innerHTML = md(text);
        body.classList.remove('stream-text');
      }
    }
    const wrap = el.querySelector('.think');
    if (wrap) {
      if (msg.reasoning) {
        wrap.style.display = '';
        // Render the reasoning channel as markdown: code the model wrote while
        // thinking then gets the normal code block (Copy/Download/Preview), so it
        // is no longer trapped in an unselectable <pre>.
        const tb = wrap.querySelector('.think-body');
        if (tb) tb.innerHTML = md(msg.reasoning);
        const det = wrap.querySelector('details');
        if (det && !wrap.dataset.opened) {
          det.open = true; // open once while thinking; the user can collapse it
          wrap.dataset.opened = '1';
        }
        // Resize handle for think panel (drag to adjust width up to 50vw)
        const resize = wrap.querySelector('.think-resize');
        if (resize && !resize.dataset.bound) {
          resize.dataset.bound = '1';
          let startX = 0, startW = 0;
          const onMove = (e) => {
            const dx = (e.touches ? e.touches[0].clientX : e.clientX) - startX;
            const newW = Math.min(50 * window.innerWidth / 100, Math.max(60, startW + dx));
            wrap.style.maxWidth = newW + 'px';
          };
          const onUp = () => { window.removeEventListener('mousemove', onMove); window.removeEventListener('mouseup', onUp); window.removeEventListener('touchmove', onMove); window.removeEventListener('touchend', onUp); };
          resize.addEventListener('mousedown', (e) => { startX = e.clientX; startW = wrap.offsetWidth; window.addEventListener('mousemove', onMove); window.addEventListener('mouseup', onUp); e.preventDefault(); });
          resize.addEventListener('touchstart', (e) => { startX = e.touches[0].clientX; startW = wrap.offsetWidth; window.addEventListener('touchmove', onMove, {passive:false}); window.addEventListener('touchend', onUp); }, {passive:false});
        }
      } else {
        wrap.style.display = 'none';
      }
    }
    const tr = el.querySelector('.trace');
    if (tr) tr.innerHTML = traceHtml(msg.toolTrace);
    const wn = el.querySelector('.ws-note');
    if (wn) { wn.hidden = !msg.wsNote; wn.textContent = msg.wsNote || ''; }
    const typing = el.querySelector('.typing');
    if (typing)
      typing.hidden = !(msg.role === 'assistant' && !msg.error && !msg.content && !msg.reasoning);
    const errBox = el.querySelector('.chat-error');
    if (errBox) {
      if (msg.error) {
        errBox.hidden = false;
        errBox.innerHTML = '<span>' + esc(msg.error) + '</span><button class="retry">' +
                           esc(L().retry) + '</button>';
        const b = errBox.querySelector('.retry');
        if (b) b.onclick = () => retryAssistant(el);
      } else {
        errBox.hidden = true;
        errBox.innerHTML = '';
      }
    }
    const ml = el.querySelector('.meta-line');
    if (ml && msg.metrics) ml.textContent = metricsLine(msg.metrics);
    const pane = $('#chat');
    if (pane) pane.scrollTop = pane.scrollHeight;
  }

  async function detectStaticServer() {
    if (location.protocol !== 'file:') return;
    // A file:// UI cannot know the engine port. Probe the local range instead
    // of silently pointing at the wrong one (served UI uses location.origin).
    for (let p = 8080; p <= 8100; p++) {
      try {
        const opts = { cache: 'no-store' };
        if (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) opts.signal = AbortSignal.timeout(400);
        const r = await fetch('http://127.0.0.1:' + p + '/api/info', opts);
        if (!r.ok) continue;
        const j = await r.json();
        if (j && typeof j.root_url === 'string') {
          settings.api = 'http://127.0.0.1:' + p;
          saveSettings();
          return;
        }
      } catch {}
    }
  }

  /* ---------------------------------------------------------------- models */
  const sleep = (ms) => new Promise(r => setTimeout(r, ms));

  function toast(msg, bad) {
    const el = $('#toast');
    if (!el) return;
    el.textContent = msg;
    el.classList.toggle('bad', !!bad);
    el.classList.add('show');
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove('show'), 2800);
  }

  async function getInfo() {
    const r = await fetch(settings.api + '/api/info', { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return await r.json();
  }

  function applyInfo(j) {
    if (!j) return;
    modelId = j.model || modelId;
    modelPath = j.model_path || modelPath;
    currentArch = j.arch || currentArch;
    if (j.ctx) ctxLimit = j.ctx;
    if (typeof j.weights_ram === 'number') weightsRamLimit = j.weights_ram;
    syncCtxSlider(j.ctx || settings.ctx);
    updateMaxtokHint();
    syncWeightsSlider(typeof j.weights_ram === 'number' ? j.weights_ram : settings.weightsRam);
    {
      const ld = j.load;
      const note = $('#mtpNote');
      if (ld && typeof ld.mtp_active === 'boolean' && note) {
        note.textContent = ld.mtp_active
          ? 'MTP is active for this model (draft depth ' + (ld.mtp_n || 1) + ').'
          : (ld.mtp ? 'This file has no nextn/MTP block - running without speculation.'
                    : 'MTP is off for this load.');
      }
    }
    if (j.models_dir) modelsDir = j.models_dir;
    {
)HTML"
R"HTML(      const dn = $('#draftNote');
      if (dn) {
        const d = j.load && j.load.draft;
        dn.textContent = d ? (d.split(/[\\/]/).pop() + ' – ' + L().draftAttached) : L().draftHint;
      }
    }
    $('#modelName').textContent = j.model || 'no model';
    $('#ctxChip').textContent = 'ctx ' + (j.ctx || '-');
    $('#sideModel').textContent = j.model || 'no model';
    $('#dot').classList.remove('bad');
    const rd = $('#railDot'); if (rd) rd.classList.remove('bad');
    const bs = $('#buildStamp');
    if (bs) {
      const no = j.build_no ? j.build_no : 'dev';
      bs.textContent = 'build ' + no + (j.build_stamp && j.build_stamp !== 'dev' ? ' · ' + j.build_stamp : '');
    }
    updateLoadBanner(j.load);
    renderApiChip();
    if (!$('#modal').classList.contains('open')) applyReasoningForModel();
    if ($('#modelsModal').classList.contains('open')) syncConn(j);
    try { window.dispatchEvent(new CustomEvent('aultrai:server-state', { detail: { online: true } })); } catch {}
  }

  async function loadModels() {
    try {
      const info = await getInfo();
      applyInfo(info);
      refreshVision().then(() => renderAttach());
      if (!firstRunChecked) {
        firstRunChecked = true;
        const idle = !info.load || info.load.state === 'idle' || info.load.state === 'error';
        // First screen when the deferred server has no model: the chooser.
        if (!info.model && idle && qs.get('models') !== '1' && qs.get('models') !== '0')
          setTimeout(openModels, 250);
      }
    } catch (e) {
      $('#dot').classList.add('bad');
      const rd = $('#railDot'); if (rd) rd.classList.add('bad');
      $('#sideModel').textContent = L().serverDown;
      $('#modelName').textContent = '-';
      try { window.dispatchEvent(new CustomEvent('aultrai:server-state', { detail: { online: false } })); } catch {}
    }
  }

  function applyChatGate(on) {
    const inp = $('#input'), btn = $('#send');
    const was = document.body.classList.contains('model-loading');
    if (inp) {
      inp.disabled = !!on;
      inp.placeholder = on ? L().modelBusy : L().ph;
    }
    if (btn) btn.disabled = !!on || busy;
    document.body.classList.toggle('model-loading', !!on);
    if (!on && was && inp && !busy) setTimeout(() => inp.focus(), 0);
  }

  function updateLoadStrip(st) {
    const el = $('#loadStrip');
    if (!el) return;
    const spin = el.querySelector('.ls-spinner');
    const text = $('#loadStripText');
    const sub = $('#loadStripSub');
    const retry = $('#loadStripRetry');
    if (st && st.state === 'loading') {
      el.hidden = false;
      if (spin) spin.hidden = false;
      if (retry) retry.hidden = true;
      const name = st.target || '';
      if (text) text.textContent = L().loadingModel + (name ? ' ' + name : '…');
      const secs = Math.max(0, Math.round((st.elapsed_ms || 0) / 1000));
      let extra = secs + ' s';
      if (typeof st.percent === 'number') extra += ' · ' + st.percent.toFixed(0) + '%';
      if (typeof st.eta_s === 'number') extra += ' · ETA ' + Math.max(0, Math.round(st.eta_s)) + ' s';
      if (sub) sub.textContent = extra;
    } else if (st && st.state === 'error') {
      el.hidden = false;
      if (spin) spin.hidden = true;
      if (retry) retry.hidden = false;
      if (text) text.textContent = L().loadFailed + ' ' + (st.error || '');
      if (sub) sub.textContent = st.target || '';
    } else {
      el.hidden = true;
    }
  }

  $('#loadStripRetry').onclick = () => {
    const p = lastLoadPath || (loadInfo && loadInfo.target) || '';
    if (p && !loading) startLoad(p, ctxLimit);
  };

  function setLoading(on, target) {
    loading = !!on;
    const banner = $('#loadBanner'), loader = $('#loader');
    if (banner) banner.hidden = !on;
    if (loader) loader.hidden = !on;
    if ($('#loadModel')) $('#loadModel').disabled = on || !selectedPath;
    if ($('#scanModels')) $('#scanModels').disabled = on;
    if ($('#loadPathModel')) $('#loadPathModel').disabled = on;
    if ($('#pickModel')) $('#pickModel').disabled = on;
    if (pickPle) pickPle.disabled = on;
    if (plePathInput) plePathInput.disabled = on;
    applyChatGate(on);
    if (on) {
      updateLoadStrip({ state: 'loading', target: target || modelId || '', elapsed_ms: 0 });
    } else if (!loadInfo || loadInfo.state !== 'error') {
      updateLoadStrip(null);
    }
    if (on) {
      const t = L();
      const label = target || modelId || '';
      if ($('#loadBannerText')) $('#loadBannerText').textContent = t.loadingModel + ' ' + label;
      if ($('#loaderTitle')) $('#loaderTitle').textContent = t.loadingModel + ' ' + label;
      if ($('#loaderTime')) $('#loaderTime').textContent = '';
      if ($('#loaderPhase')) $('#loaderPhase').textContent = t.phaseRead;
      if ($('#sideModel')) $('#sideModel').textContent = t.loadingModel + ' ' + label;
    }
  }

  function phaseFor(ms) {
    const t = L(), s = (ms || 0) / 1000;
    if (s < 5) return t.phaseRead;
    if (s < 18) return t.phaseWeights;
    if (s < 32) return t.phaseGraphs;
    if (s < 60) return t.phaseWarm;
    return t.phaseAlmost;
  }

  function updateLoadBanner(st) {
    if (!st) return;
    loadInfo = st;
    if (typeof st.weights_ram === 'number') {
      weightsRamLimit = st.weights_ram;
      syncWeightsSlider(st.weights_ram);
    }
    if (st.state === 'error') {
      loading = false;
      if ($('#loadBanner')) $('#loadBanner').hidden = true;
      if ($('#loader')) $('#loader').hidden = true;
      applyChatGate(false);
      updateLoadStrip(st);
      return;
    }
    const on = st.state === 'loading';
    if (!on) {
      if (loading) setLoading(false);
      else {
        if ($('#loadBanner')) $('#loadBanner').hidden = true;
        if ($('#loader')) $('#loader').hidden = true;
        applyChatGate(false);
      }
      updateLoadStrip(null);
      return;
    }
    loading = true;
    applyChatGate(true);
    const t = L();
    const secs = Math.max(0, Math.round((st.elapsed_ms || 0) / 1000));
    const label = st.target || '';
    if ($('#loadBanner')) $('#loadBanner').hidden = false;
    if ($('#loader')) $('#loader').hidden = false;
    if ($('#loadBannerText')) $('#loadBannerText').textContent = t.loadingModel + ' ' + label + ' · ' + secs + ' ' + t.seconds;
    if ($('#loaderTitle')) $('#loaderTitle').textContent = t.loadingModel + ' ' + label;
    if ($('#loaderTime')) $('#loaderTime').textContent = secs + ' ' + t.seconds;
    if ($('#loaderPhase')) $('#loaderPhase').textContent = phaseFor(st.elapsed_ms || 0);
    $('#modelName').textContent = t.loadingModel + '…';
    $('#sideModel').textContent = t.loadingModel + ' ' + label;
    if ($('#loadModel')) $('#loadModel').disabled = true;
    if ($('#scanModels')) $('#scanModels').disabled = true;
    if ($('#loadPathModel')) $('#loadPathModel').disabled = true;
    if ($('#pickModel')) $('#pickModel').disabled = true;
    if (pickPle) pickPle.disabled = true;
    if (plePathInput) plePathInput.disabled = true;
    updateLoadStrip(st);
  }

  async function startLoad(path, wantCtx, wantWeightsRam) {
    if (!path || loading) return false;
    const draftEl = $('#draftPath');
    const draft = draftEl ? draftEl.value.trim() : (lastDraftPath || '');
    lastLoadPath = path;
    lastModelPath = path;
    lastDraftPath = draft;
    savePaths();
    setLoading(true, path.split(/[\\/]/).pop());
    try {
      const r = await fetch(settings.api + '/api/load', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: path,
          ctx: wantCtx || settings.ctx || 65536,
          weights_ram: wantWeightsRam ?? settings.weightsRam ?? 100,
          mtp: settings.mtp !== false,
          mtp_n: Math.min(2, Math.max(1, settings.mtpN || 1)),
          ple: (plePathInput && plePathInput.value || '').trim() || undefined,
          draft: draft || undefined
        })
      });
      const j = await r.json().catch(() => ({}));
      if (typeof j.weights_ram === 'number') {
        weightsRamLimit = j.weights_ram;
        syncWeightsSlider(j.weights_ram);
      }
      if (!r.ok || !j.ok) {
        setLoading(false);
        toast(L().loadFailed + ' ' + (j.error || ('HTTP ' + r.status)), true);
        await loadModels();
        return false;
      }
      for (;;) {
        await sleep(700);
        let info;
        try { info = await getInfo(); } catch { continue; }
        applyInfo(info);
        if (!info.load || info.load.state !== 'loading') {
          setLoading(false);
          const failed = !!(info.load && info.load.state === 'error');
          if (failed) {
            toast(L().loadFailed + ' ' + (info.load.error || ''), true);
          } else {
            toast(L().modelReady);
            $('#modelsModal').classList.remove('open'); // first-run chooser closes
          }
          await loadModels();
          if ($('#modelsModal').classList.contains('open')) await fetchModels(modelsDir);
          return !failed;
        }
      }
    } catch (e) {
      setLoading(false);
      toast(L().loadFailed + ' ' + e.message, true);
      await loadModels();
      return false;
    }
  }

  async function fetchModels(dir) {
    try {
      const q = dir ? '?dir=' + encodeURIComponent(dir) : '';
      const r = await fetch(settings.api + '/api/models' + q, { cache: 'no-store' });
      const j = await r.json();
      models = j.models || [];
      modelsDir = j.dir || dir || modelsDir;
      if (j.current) modelId = j.current;
      if (j.current_path) modelPath = j.current_path;
      if (j.ctx) ctxLimit = j.ctx;
      if (typeof j.weights_ram === 'number') {
        weightsRamLimit = j.weights_ram;
        syncWeightsSlider(j.weights_ram);
      }
      const cur = models.find(m => m.name === modelId);
      if (!selectedPath || !models.some(m => m.path === selectedPath))
        selectedPath = (cur && cur.path) || (models[0] && models[0].path) || '';
      renderModels();
      syncConn();
      return j;
    } catch (e) {
      models = [];
      renderModels(true);
      return null;
    }
  }

  function renderModels(err) {
    const box = $('#modelList');
    if (!box) return;
    const t = L();
    if (err) { box.innerHTML = '<div class="muted-note">' + esc(t.serverDown) + '</div>'; return; }
    if (!models.length) { box.innerHTML = '<div class="muted-note">' + esc(t.noModels) + '</div>'; return; }
    const sorted = models.slice().sort((a, b) =>
      (Number(b.loaded) - Number(a.loaded)) ||
      (Number(b.supported) - Number(a.supported)) ||
      String(a.name).localeCompare(String(b.name)));
    box.innerHTML = sorted.map(m => {
      const sel = m.path === selectedPath ? ' selected' : '';
      const badges = [];
      if (m.loaded) badges.push('<span class="badge active">' + esc(t.active) + '</span>');
      if (!m.supported) badges.push('<span class="badge bad">' + esc(t.unsupported) + '</span>');
      const meta = [m.arch, m.quant, (m.gb || 0).toFixed(2) + ' GB'].filter(Boolean).join(' · ');
      return '<button class="model-card' + sel + '" data-path="' + esc(m.path || '') + '">' +
        '<div class="mc-main"><div class="mc-name">' + esc(m.name) + '</div>' +
        '<div class="mc-meta">' + esc(meta) + (m.mixed && m.mix ? ' · ' + esc(m.mix) : '') + '</div>' +
        (m.reason ? '<div class="mc-reason">' + esc(m.reason) + '</div>' : '') +
        '</div><div class="mc-badges">' + badges.join(' ') + '</div></button>';
    }).join('');
    const hint = $('#modelHint');
    if (hint) hint.textContent = '';
    box.querySelectorAll('.model-card').forEach(el => {
      el.onclick = () => {
        selectedPath = el.dataset.path || '';
        box.querySelectorAll('.model-card').forEach(x => x.classList.toggle('selected', x === el));
        const m = models.find(x => x.path === selectedPath);
        if ($('#loadModel')) $('#loadModel').disabled = loading || !m || !m.supported;
)HTML"
R"HTML(        if (hint) hint.textContent = m && !m.supported ? (m.reason || '') : '';
      };
      el.ondblclick = () => {
        const m = models.find(x => x.path === el.dataset.path);
        if (m && m.supported && !loading) startLoad(m.path, ctxLimit);
      };
    });
    const cur = models.find(m => m.path === selectedPath);
    if ($('#loadModel')) $('#loadModel').disabled = loading || !cur || !cur.supported;
  }

  function apiBase() {
    const raw = (settings.api || location.origin || '').replace(/\/+$/, '');
    const root = raw.replace(/\/v1$/, '');
    return root ? root + '/v1' : '';
  }

  function renderApiChip() {
    const el = $('#apiChip');
    if (!el) return;
    const url = apiBase();
    const span = el.querySelector('.api-url');
    if (span) span.textContent = url || '—';
    el.dataset.url = url;
    el.title = L().apiChipTitle || 'OpenAI-compatible base URL';
  }

  function syncConn(info) {
    const j = info || {};
    const root = (settings.api || j.root_url || '').replace(/\/+$/, '').replace(/\/v1$/, '');
    const base = root ? root + '/v1' : (j.base_url || '');
    const model = j.model || modelId || '';
    const ctx = j.ctx || ctxLimit || 0;
    if ($('#connBase')) $('#connBase').value = base;
    if ($('#connModel')) $('#connModel').value = model;
    if ($('#connCtx')) $('#connCtx').value = ctx ? String(ctx) : '-';
    if ($('#snipContinue')) $('#snipContinue').textContent =
      'name: Aultrai local\nversion: 1.0.0\nschema: v1\nmodels:\n' +
      '  - name: ' + model + '\n    provider: openai\n    model: ' + model + '\n' +
      '    apiBase: ' + base + '\n    apiKey: not-needed\n' +
      '    roles: [chat, edit, apply]\n    defaultCompletionOptions:\n      contextLength: ' + (ctx || 32768);
    if ($('#snipCline')) $('#snipCline').textContent =
      'Provider: OpenAI Compatible\nBase URL: ' + base + '\nAPI Key: not-needed\nModel ID: ' + model;
    if ($('#snipCurl')) $('#snipCurl').textContent =
      'curl ' + base + '/chat/completions \\\n  -H "Content-Type: application/json" \\\n' +
      '  -d \'{"model":"' + model + '","messages":[{"role":"user","content":"Hello"}]}\'';
  }

  function openModels() {
    const inp = $('#modelsDir');
    if (inp) inp.value = settings.modelsDir || modelsDir || '';
    $('#modal').classList.remove('open');
    $('#modelsModal').classList.add('open');
    const hint = $('#pickHint');
    if (hint) hint.textContent = location.protocol === 'file:' ? L().needServedUi : '';
    fetchModels(inp ? inp.value : '');
    updateLoadBanner(loadInfo);
    syncCtxSlider(ctxLimit || settings.ctx);
    syncWeightsSlider(weightsRamLimit || settings.weightsRam);
  }


  async function pollMetrics() {
    try {
      const j = await (await fetch(settings.api + '/metrics')).json();
      const last = j.last, tot = j.total;
      const tr = I18N[settings.lang] || I18N.en;
      if (!tot || !tot.requests) {
        // The server counts a request only when it finishes, so during the
        // first-ever generation the header must not claim "no requests yet".
        $('#metrics').textContent = busy ? (tr.generating || tr.noReq) : tr.noReq;
        return;
      }
      const pt = last.prompt_tokens || 0;
      const prefill = pt >= 128 ? ` · prefill ${last.prefill_tps.toFixed(0)} t/s` : '';
      $('#metrics').textContent = `ttft ${last.ttft_ms.toFixed(0)} ms${prefill} · decode ${last.decode_tps.toFixed(1)} t/s  ·  ${tot.requests} req / ${tot.tokens_out} tok`;
    } catch { $('#metrics').textContent = '—'; }
  }

  /* ---------------------------------------------------------------- attachment */
  // Files come from three places: the attach button, drag & drop anywhere in the
  // window, and Ctrl+V from the clipboard. Attach is never disabled. Text files
  // are read in-browser and actually sent (fenced, capped); images are sent only
  // when the model advertises vision; other files go as name+size only.
  // ATTACH-BEGIN (pure helpers; tests/web/attach_test.mjs extracts this block)
  const ATTACH_MAX_FILE = 128 * 1024;
  const ATTACH_MAX_TOTAL = 256 * 1024;
  const ATTACH_TEXT_EXTS = new Set(['txt', 'md', 'markdown', 'json', 'jsonc', 'yaml', 'yml',
    'xml', 'csv', 'tsv', 'log', 'ini', 'cfg', 'conf', 'toml', 'js', 'mjs', 'cjs', 'ts', 'tsx',
    'jsx', 'vue', 'css', 'scss', 'sass', 'less', 'html', 'htm', 'c', 'cc', 'cpp', 'cxx', 'h',
    'hpp', 'cs', 'java', 'py', 'rb', 'go', 'rs', 'php', 'sh', 'bash', 'ps1', 'bat', 'cmd',
    'lua', 'sql', 'r', 'jl', 'swift', 'kt', 'kts', 'scala', 'pl', 'pm', 'tex', 'text']);
  const ATTACH_IMAGE_EXTS = new Set(['png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp', 'svg', 'ico', 'avif']);
  function attachExt(name) {
    const m = String(name || '').match(/\.([A-Za-z0-9]+)$/);
    return m ? m[1].toLowerCase() : '';
  }
  function classifyAttach(name, type) {
    const t = String(type || '').toLowerCase();
    const ext = attachExt(name);
    const base = String(name || '').toLowerCase().split(/[\\/]/).pop();
    if (t.startsWith('image/') || ATTACH_IMAGE_EXTS.has(ext)) return 'image';
    if (['dockerfile', 'makefile', 'makefile', 'cmakelists.txt'].includes(base)) return 'text';
    if (t.startsWith('text/') || t === 'application/json' || t === 'application/xml' ||
        t.endsWith('+json') || t.endsWith('+xml') || ATTACH_TEXT_EXTS.has(ext)) return 'text';
    return 'other';
  }
  function attachFmtSize(n) {
    n = Number(n) || 0;
    if (n >= 1024 * 1024) return (n / (1024 * 1024)).toFixed(1) + ' MB';
    if (n >= 1024) return (n / 1024).toFixed(1) + ' KB';
    return n + ' B';
  }
  // items: [{name,type,size,text,dataUrl}] -> {blocks, imageParts, statuses}
  function planAttachments(items, vision) {
    const blocks = [], imageParts = [], statuses = [];
    let remaining = ATTACH_MAX_TOTAL;
    for (const it of items || []) {
      const name = String(it.name || 'file');
      const kind = classifyAttach(name, it.type);
      const size = attachFmtSize(it.size);
      if (kind === 'text' && typeof it.text === 'string') {
        const full = it.text;
        if (remaining <= 0) {
          blocks.push('[attached file: ' + name + ' — truncated: total attach limit (256 KB) reached, content not included]');
          statuses.push('text-truncated');
          continue;
        }
        const cap = Math.min(ATTACH_MAX_FILE, remaining);
        const slice = full.slice(0, cap);
        const truncated = full.length > cap;
        remaining -= slice.length;
        blocks.push('[attached file: ' + name + (truncated
          ? ' — truncated to first ' + slice.length + ' of ' + full.length + ' characters]' : ']') +
          '\n```\n' + slice + '\n```');
        statuses.push(truncated ? 'text-truncated' : 'text');
      } else if (kind === 'image') {
        if (vision && it.dataUrl) {
          imageParts.push({ type: 'image_url', image_url: { url: it.dataUrl } });
          statuses.push('image');
        } else {
          blocks.push('[attached image: ' + name + ' (' + size + ') — not sent - no vision tower (mmproj)]');
          statuses.push('image-not-sent');
        }
      } else {
        blocks.push('[attached file: ' + name + ' (' + size + ') — name and size only; content not sent]');
        statuses.push('other');
      }
    }
    return { blocks, imageParts, statuses };
  }
  // ATTACH-END
  function attachStatusText(status) {
    return ({
      'text': 'text sent',
      'text-truncated': 'text truncated',
      'image': 'image sent',
      'image-not-sent': 'not sent - no vision tower (mmproj)',
      'other': 'name + size only'
    })[status] || '';
  }
  function attachProvisionalStatus(a) {
    if (a.status) return a.status;
    if (a.kind === 'text') return (a.text != null && a.text.length > ATTACH_MAX_FILE) ? 'text-truncated' : 'text';
    if (a.kind === 'image') return visionKnown === false ? 'image-not-sent' : (visionKnown ? 'image' : 'other');
    return 'other';
  }
  async function refreshVision() {
    try {
      const r = await fetch(settings.api + '/v1/models', { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const j = await r.json();
      const list = (j && (j.data || j.models)) || [];
      const cur = list.find(m => m && m.id === 'aultrai') || list.find(m => m && m.id === modelId) || list[0];
      visionKnown = !!(cur && cur.capabilities && cur.capabilities.vision === true);
    } catch { visionKnown = false; }
    return visionKnown;
  }
  function readAttachText(f) {
    return new Promise((res, rej) => {
      const r = new FileReader();
      r.onload = () => res(String(r.result || ''));
      r.onerror = () => rej(r.error || new Error('read failed'));
      r.readAsText(f, 'UTF-8');
    });
  }
  function readAttachDataUrl(f) {
    return new Promise((res, rej) => {
      const r = new FileReader();
      r.onload = () => res(String(r.result || ''));
      r.onerror = () => rej(r.error || new Error('read failed'));
      r.readAsDataURL(f);
    });
  }
  function renderAttach() {
    const p = $('#attachPreview');
    if (!attached.length) { p.style.display = 'none'; p.innerHTML = ''; return; }
    p.style.display = 'flex';
    p.innerHTML = attached.map((a, i) =>
      '<div class="attach-chip">' + (a.url ? '<img src="' + a.url + '" alt="">' : '<span class="doc"></span>') +
      '<span class="nm">' + esc(a.name) + '</span>' +
      '<span class="st">' + esc(attachStatusText(attachProvisionalStatus(a))) + '</span>' +
      '<button class="x" data-i="' + i + '" title="Odobrat">×</button></div>').join('');
    p.querySelectorAll('button.x').forEach(b => {
      b.onclick = () => {
        const i = +b.dataset.i;
        if (attached[i] && attached[i].url) URL.revokeObjectURL(attached[i].url);
        attached.splice(i, 1);
        renderAttach();
      };
    });
  }
  function addFiles(files) {
    for (const f of files) {
      if (!f) continue;
      const name = f.name || ('clipboard-' + new Date().toISOString().replace(/[:.]/g, '-') + '.png');
      const kind = classifyAttach(name, f.type || '');
      const a = {
        name, type: f.type || '', kind, size: f.size || 0,
        url: kind === 'image' ? URL.createObjectURL(f) : null,
        file: f, text: null, _ready: null
      };
      if (kind === 'text' && (f.size || 0) <= 16 * 1024 * 1024) {
        a._ready = readAttachText(f)
          .then(t => { a.text = t; renderAttach(); })
          .catch(() => { a.text = null; renderAttach(); });
      }
      attached.push(a);
    }
    renderAttach();
  }
  $('#attach').onclick = () => $('#file').click();
  function syncToolsToggle() {
    const b = $('#toolsToggle');
    if (!b) return;
    const on = !settings.tools || settings.tools.on !== false;
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
    b.classList.toggle('on', on);
  }
  if ($('#toolsToggle')) {
    $('#toolsToggle').onclick = () => {
      if (!settings.tools) settings.tools = { ...DEFAULTS.tools };
      settings.tools.on = !(settings.tools.on !== false);
      saveSettings();
      syncToolsToggle();
    };
  }
  $('#file').onchange = (e) => { addFiles([...e.target.files]); e.target.value = ''; };
  let dragDepth = 0;
  const dropOv = $('#dropOverlay');
  document.addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; if (dropOv) dropOv.classList.add('on'); });
  document.addEventListener('dragover', (e) => { e.preventDefault(); });
  document.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; if (dropOv) dropOv.classList.remove('on'); } });
  document.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    if (dropOv) dropOv.classList.remove('on');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) addFiles([...e.dataTransfer.files]);
  });
  document.addEventListener('paste', (e) => {
    if (!e.clipboardData) return;
    const files = [...e.clipboardData.items].filter(it => it.kind === 'file')
)HTML"
R"HTML(      .map(it => it.getAsFile()).filter(Boolean);
    if (files.length) { e.preventDefault(); addFiles(files); }
  });

  /* ---------------------------------------------------------------- context */
  function showCtxBar(on) {
    const b = $('#ctxBar');
    if (b) b.style.display = on ? 'flex' : 'none';
  }
  function updateCtx(m) {
    if (!m) return;
    const used = (m.prompt_tokens || 0) + (m.gen_tokens || 0);
    const chip = $('#ctxChip');
    if (chip) chip.textContent = 'ctx ' + (used / 1000).toFixed(1) + 'k / ' + (ctxLimit / 1000).toFixed(0) + 'k';
    showCtxBar(used > ctxLimit * 0.85);
  }
  function makeThumb(url) {
    return new Promise((res) => {
      const img = new Image();
      img.onload = () => {
        const max = 220;
        const s = Math.min(1, max / Math.max(img.width, img.height));
        const c = document.createElement('canvas');
        c.width = Math.max(1, Math.round(img.width * s));
        c.height = Math.max(1, Math.round(img.height * s));
        const g = c.getContext('2d');
        g.drawImage(img, 0, 0, c.width, c.height);
        try { res(c.toDataURL('image/jpeg', 0.72)); } catch { res(null); }
      };
      img.onerror = () => res(null);
      img.src = url;
    });
  }

  async function growCtx() {
    if (loading) return;
    const next = Math.min(1048576, Math.max(16384, ctxLimit * 2));
    const btn = $('#ctxGrow');
    const label = btn.textContent;
    btn.disabled = true;
    btn.textContent = L().loadingModel + '…';
    const path = modelPath || ((models.find(m => m.name === modelId) || {}).path || '');
    const ok = await startLoad(path, next);
    btn.disabled = false;
    btn.textContent = label;
    if (ok) {
      settings.ctx = next; saveSettings(); syncCtxSlider(next);
      showCtxBar(false);
      toast(L().modelReady);
    }
  }
  async function compactChat() {
    const c = current();
    if (!c || !c.msgs.length) return;
    const txt = c.msgs.map(m => (m.role === 'user' ? 'Pouzivatel: ' : 'Asistent: ') +
      ((m.content || '') + (m.reasoning ? ' (' + m.reasoning + ')' : ''))).join('\n').slice(-14000);
    const btn = $('#ctxCompact');
    btn.disabled = true;
    btn.textContent = 'zhrnujem…';
    try {
      const res = await fetch(settings.api + '/v1/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: 'x', max_tokens: 400, temperature: 0.2, stream: false, no_think: true,
          messages: [
            { role: 'system', content: 'Zhrn obsah rozhovoru v slovencine. Zachovaj fakty, mena, cisla, rozhodnutia a otvorene ulohy. Max 12 odrazok.' },
            { role: 'user', content: txt }
          ]
        })
      });
      const j = await res.json();
      const sum = (j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content) || '';
      if (sum) {
        c.msgs = [
          { role: 'user', content: '[Zhrnutie predchadzajuceho rozhovoru]\n' + sum },
          { role: 'assistant', content: 'Rozumiem. Pokracujeme so zhrnutim v kontexte.' }
        ];
        saveChats(); renderList(); renderChat();
        $('#ctxChip').textContent = 'ctx 0.0k / ' + (ctxLimit / 1000).toFixed(0) + 'k';
        showCtxBar(false);
      }
    } catch (e) { /* ignore */ }
    btn.disabled = false;
    btn.textContent = 'Kompaktovat kontext';
  }
  $('#ctxGrow').onclick = growCtx;
  $('#ctxCompact').onclick = compactChat;

  // Context slider (Models modal): picking a value reloads the model with that
  // KV size; the choice is persisted so restarts keep it.
  const ctxSlider = $('#ctxSlider');
  const ctxApply = $('#ctxApply');
  const ctxK = (v) => v >= 1048576 ? '1M' : (v / 1024) + 'k';
  let ctxPending = false;
  function updateCtxApply() {
    if (!ctxApply || !ctxSlider) return;
    const loaded = !!(modelId || modelPath);
    const changed = loaded && +ctxSlider.value !== (ctxLimit || 0);
    ctxPending = changed;
    ctxApply.hidden = !changed;
    ctxApply.disabled = loading || !changed;
  }
  function syncCtxSlider(v) {
    if (!ctxSlider) return;
    if (!ctxPending && document.activeElement !== ctxSlider && v) ctxSlider.value = String(v);
    const lab = $('#ctxSliderVal');
    if (lab) lab.textContent = ctxK(+ctxSlider.value);
    updateCtxApply();
  }
  if (ctxSlider) {
    ctxSlider.addEventListener('input', () => {
      const lab = $('#ctxSliderVal');
      if (lab) lab.textContent = ctxK(+ctxSlider.value);
      updateCtxApply();
    });
    ctxSlider.addEventListener('change', () => {
      settings.ctx = +ctxSlider.value;
      saveSettings();
      // No reload here: with a model loaded, Apply appears; without one, the
      // saved value is used by the next load.
      updateCtxApply();
    });
  }
  if (ctxApply) {
    ctxApply.addEventListener('click', async () => {
      if (loading || !ctxSlider) return;
      const v = +ctxSlider.value;
      const path = modelPath || lastLoadPath || ((models.find(m => m.name === modelId) || {}).path || '');
      if (!path) return;
      settings.ctx = v; saveSettings();
      ctxApply.disabled = true;
      const ok = await startLoad(path, v);
      if (ok) {
        ctxLimit = v;
        ctxPending = false;
        updateCtxApply();
      } else {
        updateCtxApply();
      }
    });
  }

  // Weights-in-RAM slider (Models modal): how much of the weights stays in RAM;
  // the rest streams from disk. Changing it reloads the model.
  const weightsSlider = $('#weightsSlider');
  function syncWeightsSlider(v) {
    if (!weightsSlider) return;
    const n = Number(v);
    if (document.activeElement !== weightsSlider && Number.isFinite(n) && n >= 10)
      weightsSlider.value = String(n);
    const lab = $('#weightsSliderVal');
    if (lab) lab.textContent = (+weightsSlider.value) + '%';
  }
  if (weightsSlider) {
    weightsSlider.addEventListener('input', () => {
      const lab = $('#weightsSliderVal');
      if (lab) lab.textContent = (+weightsSlider.value) + '%';
    });
    weightsSlider.addEventListener('change', async () => {
      const v = +weightsSlider.value;
      settings.weightsRam = v; saveSettings();
      const path = modelPath || lastLoadPath || ((models.find(m => m.name === modelId) || {}).path || '');
      if (path && !loading) await startLoad(path, ctxLimit || settings.ctx, v);
    });
  }

  // MTP speculative decoding (Models modal): on by default; the engine turns it
  // off automatically for files without a nextn/MTP block. Toggling reloads.
  const mtpToggle = $('#mtpToggle');
  const mtpDepth = $('#mtpDepth');
  function syncMtpControls() {
    if (mtpToggle) mtpToggle.checked = settings.mtp !== false;
    if (mtpDepth) {
      mtpDepth.value = String(settings.mtpN === 2 ? 2 : 1);
      mtpDepth.disabled = settings.mtp === false;
    }
  }
  function reloadForMtp() {
    const path = modelPath || lastLoadPath || ((models.find(m => m.name === modelId) || {}).path || '');
    if (path && !loading) return startLoad(path, ctxLimit || settings.ctx);
    return Promise.resolve(false);
  }
  if (mtpToggle) {
    mtpToggle.addEventListener('change', async () => {
      settings.mtp = mtpToggle.checked; saveSettings(); syncMtpControls();
      await reloadForMtp();
    });
  }
  if (mtpDepth) {
    mtpDepth.addEventListener('change', async () => {
      settings.mtpN = +mtpDepth.value === 2 ? 2 : 1; saveSettings(); syncMtpControls();
      if (settings.mtp !== false) await reloadForMtp();
    });
  }
  syncMtpControls();

  /* ---------------------------------------------------------------- send */
  function history(c, skip) {
    const sys = {
      role: 'system',
      content: settings.lang === 'sk'
        ? 'Odpovedaj v slovenčine, ak používateľ píše po slovensky. Buď stručný a konkrétny.'
        : 'Answer in English unless the user writes in another language. Be concise and concrete.'
    };
    const out = settings.raw ? [] : [sys];
    for (const m of c.msgs) {
      if (m === skip) continue;
      if (m.role === 'assistant' && m.reasoning) out.push({ role: 'assistant', content: m.reasoning + '</think>\n\n' + m.content });
      else out.push({ role: m.role, content: m.parts ? m.parts : m.content });
    }
    return out;
  }

  // TOOL-POLICY-BEGIN (pure helpers; tests/web/tool_policy_test.mjs extracts this block)
  // Tool-carrying requests are capped: MiniCPM5 at >=0.5 writes a plan/code into
  // the chat and never calls the tool. The user setting itself is not changed.
  function requestTemperature(userTemp, hasTools) {
    const t = Number(userTemp);
    const base = Number.isFinite(t) ? t : 0.7;
    return hasTools ? Math.min(base, 0.3) : base;
  }
  function answerTemperature(userTemp) { return requestTemperature(userTemp, false); }
  // Per-turn totals accumulate across tool rounds: each round's server metrics
  // (prompt/prefill + gen/decode tokens) are summed, never overwritten.
  function accumulateTurnMetrics(agg, met) {
    const a = agg || { prompt_tokens: 0, gen_tokens: 0, rounds: 0 };
    a.prompt_tokens += Number(met && met.prompt_tokens) || 0;
    a.gen_tokens += Number(met && met.gen_tokens) || 0;
    a.rounds += 1;
    return a;
  }
  function toolMaxTokens(maxtok) {
    const n = Number(maxtok);
    const base = Number.isFinite(n) && n > 0 ? Math.round(n) : 50000;
    return Math.min(100000, Math.max(1, base));
  }
  function wantsWebTools(text) {
    const s = String(text || '').toLowerCase();
    if (/https?:\/\//.test(s) || /\bwww\./.test(s)) return true;
    if (/(^|[^a-z])(search|find|lookup|latest|today|tonight|current|time|date|day|weather|news|price|release)([^a-z]|$)/.test(s)) return true;
    return /(hľadaj|nájdi|vyhľadaj|dnes|teraz|aktuál|čas|dátum|počasie|správy)/.test(s);
  }
  // A file-creation request (creation verb + file/app artifact). Used to
  // retry once when the model answers such a request in prose instead of
  // calling ws_write; plain questions must not trigger the retry. Diacritics
  // are folded first because "\b" is ASCII-only and would miss Slovak endings
  // such as "napíš".
  function asciiFold(s) {
    return String(s == null ? '' : s).toLowerCase()
      .normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  }
  function wantsFiles(text) {
    const s = asciiFold(text);
    const verb = /\b(create|build|make|write|generate|develop|implement|code|sprav(?:i|it|is|te)?|pridaj(?:te)?|pridat|nakoduj(?:te)?|nakodovat|napis(?:i|it|is|te)?|vytvor(?:i|it|is|te)?|urob(?:i|it|is|te)?|postav(?:i|it|is|te)?|vyrob(?:i|it|is|te)?)\b/.test(s);
    if (!verb) return false;
    return /\b(files?|html|games?|apps?|applications?|websites?|webpages?|webstrank\w*|pages?|scripts?|programs?|projects?|subory?|suboroch|subor|stranky?|stranku|aplikacie|aplikaciu|hru|hier|hra|hadik\w*|kalkulack\w*)\b/.test(s)
      || /\b[\w-]+\.(?:html?|css|js|mjs|ts|tsx|jsx|py|json|md|txt|c|cpp|h|hpp|cs|rs|go|sh|bat|ps1|xml|yaml|yml)\b/i.test(s);
  }
  // TOOL-POLICY-END

  // SALVAGE-BEGIN (pure code-fence extraction; tests/web/salvage_test.mjs)
  // When a file request still ends in prose, fenced code blocks are written
  // into the conversation workspace instead of being lost. The helpers are
  // pure so the node tests can exercise every filename hint.
  const FENCE_LANG_DEFAULT = {
    html: 'index.html', htm: 'index.html',
    js: 'game.js', javascript: 'game.js', mjs: 'game.js',
    css: 'style.css'
  };
  function fenceHint(value) {
    return String(value || '').trim().replace(/^["'`]+|["'`]+$/g, '');
  }
  function hintFromInfo(info) {
    const m = String(info || '').match(/(?:^|\s)(?:path|file(?:name)?)\s*[=:]\s*["'`]?([^\s"'`]+)/i);
    return m ? fenceHint(m[1]) : '';
  }
  function hintFromFirstLine(code) {
    const first = String(code || '').replace(/^\uFEFF/, '').split(/\r?\n/)[0] || '';
    let m = first.match(/^(?:\/\/|#|--|;)\s*(?:file(?:name)?|path)\s*[:=]\s*([^\s*]+)/i);
    if (m) return fenceHint(m[1]);
)HTML"
R"HTML(    m = first.match(/^\/\*\s*(?:file(?:name)?|path)\s*[:=]\s*([^\s*]+)/i);
    if (m) return fenceHint(m[1]);
    m = first.match(/^<!--\s*([\w./\\-]+\.[A-Za-z0-9]+)\s*-->/);
    return m ? fenceHint(m[1]) : '';
  }
  function hintNearFence(text, start, end) {
    const src = String(text || '');
    const re = /(?:^|[^A-Za-z])(?:filename|file\s*name|file|path|subor)\s*[:=]\s*["'`]?([\w./\\-]+\.[A-Za-z0-9]+)/gi;
    const before = src.slice(Math.max(0, start - 240), start);
    let last = '', m;
    while ((m = re.exec(before))) last = m[1];
    if (last) return fenceHint(last);
    const after = src.slice(end, Math.min(src.length, end + 120));
    m = after.match(re);
    return m ? fenceHint(m[1]) : '';
  }
  function extractCodeFiles(text) {
    const src = String(text || '');
    const out = [];
    const used = new Set();
    const re = /```([^\n`]*)\r?\n([\s\S]*?)```/g;
    let m;
    while ((m = re.exec(src))) {
      const info = (m[1] || '').trim();
      const code = m[2] || '';
      const lang = ((info.match(/^[A-Za-z0-9_+#.-]+/) || [''])[0] || '').toLowerCase();
      let p = hintFromInfo(info) || hintFromFirstLine(code) ||
              hintNearFence(src, m.index, m.index + m[0].length) ||
              FENCE_LANG_DEFAULT[lang] || '';
      if (!p) continue;
      const key = p.replace(/\\/g, '/').toLowerCase();
      if (used.has(key)) continue;   // two fences without a hint are ambiguous
      used.add(key);
      out.push({ lang: lang, path: p, content: code });
    }
    return out;
  }
  // SALVAGE-END

  function enabledTools(lastUser) {
    const t = settings.tools || {};
    if (t.on === false) return [];
    const web = wantsWebTools(lastUser);
    return [
      web && t.fetch && { type: 'function', function: { name: 'fetch_url', description: 'Fetch a URL from the internet and return its text content.', parameters: { type: 'object', properties: { url: { type: 'string', description: 'Full http(s) URL' } }, required: ['url'] } } },
      web && t.search && { type: 'function', function: { name: 'web_search', description: 'Search the web (' + (({ ddg: 'DuckDuckGo', mojeek: 'Mojeek', searxng: 'SearXNG', custom: 'custom engine' })[settings.searchEngine] || 'DuckDuckGo') + ') and return result snippets as text.', parameters: { type: 'object', properties: { query: { type: 'string' }, engine: { type: 'string', enum: ['ddg', 'mojeek', 'searxng', 'custom'], description: 'Search engine preset; omit to use the Settings choice' } }, required: ['query'] } } },
      web && t.time && { type: 'function', function: { name: 'get_time', description: 'Return the current local date and time.', parameters: { type: 'object', properties: {} } } },
      t.files && { type: 'function', function: { name: 'ws_list', description: 'List a folder in the conversation workspace. All paths are relative to this conversation\'s folder chats/<id>/. With no path, list the conversation folder.', parameters: { type: 'object', properties: { path: { type: 'string', description: 'Folder path, relative to chats/<id>/' } } } } },
      t.files && { type: 'function', function: { name: 'ws_read', description: 'Read a text file from the conversation workspace. Paths are relative to chats/<id>/. Output is truncated after 16 KB.', parameters: { type: 'object', properties: { path: { type: 'string', description: 'File path, relative to chats/<id>/' } }, required: ['path'] } } },
      t.files && { type: 'function', function: { name: 'ws_write', description: 'Write a whole text file in the conversation workspace (paths relative to chats/<id>/). Creates parent folders. Use this to build multi-file output instead of pasting it into the chat.', parameters: { type: 'object', properties: { path: { type: 'string', description: 'File path, relative to chats/<id>/' }, content: { type: 'string', description: 'Full file content' } }, required: ['path', 'content'] } } },
      t.files && { type: 'function', function: { name: 'ws_mkdir', description: 'Create a folder in the conversation workspace (paths relative to chats/<id>/).', parameters: { type: 'object', properties: { path: { type: 'string', description: 'Folder path, relative to chats/<id>/' } }, required: ['path'] } } },
      settings.screenshot === true && { type: 'function', function: { name: 'screenshot', description: 'Capture a PNG screenshot of the screen or window the user picks and save it into the conversation workspace under chats/<id>/shots/. Returns only the saved file path and size; you cannot see the image.', parameters: { type: 'object', properties: {} } } }
    ].filter(Boolean);
  }

  function stripHtml(s) {
    return String(s)
      .replace(/<script[\s\S]*?<\/script>/gi, ' ')
      .replace(/<style[\s\S]*?<\/style>/gi, ' ')
      .replace(/<[^>]+>/g, ' ')
      .replace(/&nbsp;/gi, ' ')
      .replace(/&amp;/gi, '&')
      .replace(/&lt;/gi, '<')
      .replace(/&gt;/gi, '>')
      .replace(/&#x?[0-9a-f]+;/gi, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function toolBytes(n) {
    n = Number(n) || 0;
    const u = ['B', 'KB', 'MB', 'GB'];
    let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return (i ? n.toFixed(1) : Math.round(n)) + ' ' + u[i];
  }

  function convIdOf(c) {
    let ok = false;
    if (c.id) { try { AulWs.convDir(c.id); ok = true; } catch {} }
    if (!ok) { c.id = uid(); saveChats(); renderList(); }
    return c.id;
  }

  function wsResolve(c, p) { return AulWs.resolve(convIdOf(c), p); }

  function notifyWsChanged(full) {
    try { window.dispatchEvent(new CustomEvent('aultrai:ws-changed', { detail: { path: full } })); } catch {}
  }

  // Prose salvage: write fenced code blocks the model pasted into the chat
  // instead of calling ws_write. Used only for file requests and only while
  // no ws_write has succeeded yet. Each file keeps the model's exact content.
  async function salvageFiles(c, assistant) {
    const files = extractCodeFiles(assistant.content || '');
    if (!files.length) return 0;
    const sig = (ctrl && ctrl.signal) ? ctrl.signal : undefined;
    const signal = (typeof AbortSignal !== 'undefined' && AbortSignal.any && typeof AbortSignal.timeout === 'function')
      ? AbortSignal.any(sig ? [sig, AbortSignal.timeout(20000)] : [AbortSignal.timeout(20000)])
      : sig;
    let written = 0, lastErr = '';
    for (const f of files) {
      const full = wsResolve(c, f.path);
      try {
        const r = await fetch(settings.api + '/api/ws/file?path=' + encodeURIComponent(full), {
          method: 'PUT', headers: { 'Content-Type': 'application/json' },
          body: f.content, signal
        });
        if (!r.ok) {
          let msg = 'HTTP ' + r.status;
          try { const j = await r.json(); if (j && j.error) msg = String(j.error); } catch {}
          lastErr = msg;
          continue;
        }
        written++;
        assistant.wsWrites = (assistant.wsWrites || 0) + 1;
        if (!assistant.toolTrace) assistant.toolTrace = [];
        assistant.toolTrace.push({
          name: 'ws_write (salvaged)',
          args: JSON.stringify({ path: f.path }),
          result: 'wrote ' + full + ' (' + f.content.length + ' bytes)'
        });
        notifyWsChanged(full);
      } catch (e) {
        if (e && e.name === 'AbortError') throw e;
        lastErr = (e && e.message) || String(e);
      }
    }
    if (written > 0) {
      assistant.wsNote = written + ' file' + (written > 1 ? 's' : '') +
                         ' salvaged into chats/' + convIdOf(c) + '/';
      if (lastErr) assistant.wsNote += ' (last error: ' + lastErr + ')';
    } else if (lastErr) {
      assistant.wsSalvageError = lastErr;
    }
    return written;
  }

  async function runTool(tc, c, assistant) {
    const name = tc.function && tc.function.name;
    let args = {};
    try { args = JSON.parse((tc.function && tc.function.arguments) || '{}'); } catch {}
    const sig = (ctrl && ctrl.signal) ? ctrl.signal : undefined;
    const withTimeout = () => (typeof AbortSignal !== 'undefined' && AbortSignal.any && typeof AbortSignal.timeout === 'function')
      ? AbortSignal.any(sig ? [sig, AbortSignal.timeout(20000)] : [AbortSignal.timeout(20000)])
      : sig;
    if (name === 'get_time') return new Date().toString();
    if (name === 'fetch_url') {
      const r = await fetch(settings.api + '/api/fetch?url=' + encodeURIComponent(args.url || ''), { signal: withTimeout() });
      return stripHtml(await r.text()).slice(0, 12000);
    }
    if (name === 'web_search') {
      const allowed = ['ddg', 'mojeek', 'searxng', 'custom'];
      const engine = allowed.includes(args.engine) ? args.engine
        : (allowed.includes(settings.searchEngine) ? settings.searchEngine : 'ddg');
      let u = settings.api + '/api/search?q=' + encodeURIComponent(args.query || '') + '&engine=' + encodeURIComponent(engine);
      if (engine === 'searxng') u += '&searxng_url=' + encodeURIComponent(settings.searxngUrl || '');
      if (engine === 'custom') u += '&custom_url=' + encodeURIComponent(settings.searchCustomUrl || '');
      const r = await fetch(u, { signal: withTimeout() });
      const txt = await r.text();
      if (!r.ok) return 'search error (HTTP ' + r.status + '): ' + stripHtml(txt).slice(0, 2000);
      return stripHtml(txt).slice(0, 12000);
    }
    if (name === 'screenshot') {
      // Opt-in only (Settings, default OFF). The PNG goes to the workspace via
      // the same ws upload path; the model receives only path + size as text.
      if (settings.screenshot !== true) return 'screenshot error: screenshot tool is disabled in Settings';
      if (!navigator.mediaDevices || typeof navigator.mediaDevices.getDisplayMedia !== 'function')
        return 'screenshot error: screen capture (getDisplayMedia) is not available in this browser or context';
      let stream = null;
      try {
        try { stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false }); }
        catch (e) { return 'screenshot error: permission denied or capture cancelled (' + ((e && e.name) || 'Error') + ')'; }
        const track = stream.getVideoTracks()[0];
        if (!track) return 'screenshot error: captured stream has no video track';
        const video = document.createElement('video');
        video.srcObject = stream; video.muted = true;
        await new Promise((res, rej) => {
          video.onloadedmetadata = () => res();
          video.onerror = () => rej(new Error('video load failed'));
        });
        try { await video.play(); } catch {}
        await new Promise(r => setTimeout(r, 250));
        let w = video.videoWidth || 0, h = video.videoHeight || 0;
        if (!w || !h) { try { const s = track.getSettings() || {}; w = s.width || 0; h = s.height || 0; } catch {} }
        if (!w || !h) return 'screenshot error: captured stream has no video frame';
        const canvas = document.createElement('canvas');
        canvas.width = w; canvas.height = h;
        canvas.getContext('2d').drawImage(video, 0, 0, w, h);
        const blob = await new Promise(res => canvas.toBlob(res, 'image/png'));
        if (!blob) return 'screenshot error: PNG encoding failed';
        const stamp = new Date().toISOString().replace(/[:.]/g, '-');
        const full = wsResolve(c, 'shots/screenshot-' + stamp + '.png');
        // The /api guard requires a JSON content type on body-bearing writes;
        // the ws route itself stores the raw body bytes.
        const r = await fetch(settings.api + '/api/ws/file?path=' + encodeURIComponent(full), {
          method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: blob, signal: withTimeout()
        });
        if (!r.ok) {
          let msg = 'HTTP ' + r.status;
          try { const j = await r.json(); if (j && j.error) msg = String(j.error); } catch {}
          return 'screenshot error: upload failed (' + msg + ')';
        }
        notifyWsChanged(full);
)HTML"
R"HTML(        return 'screenshot saved to ' + full + ' (' + blob.size + ' bytes). You cannot see the image; only this file path was returned.';
      } catch (e) {
        if (e && e.name === 'AbortError') throw e;
        return 'screenshot error: ' + ((e && e.message) || String(e));
      } finally {
        if (stream) stream.getTracks().forEach(t => { try { t.stop(); } catch {} });
      }
    }
    if (name === 'ws_list' || name === 'ws_read' || name === 'ws_write' || name === 'ws_mkdir') {
      // Server-side ws_abs() validates every path; this maps the call into the
      // conversation sandbox chats/<id>/ and surfaces server errors to the model.
      const call = async (method, url, body) => {
        // The /api guard requires a JSON content type on body-bearing writes;
        // the ws route itself stores the raw body, it does not parse JSON.
        const opts = { method, signal: withTimeout(), cache: 'no-store' };
        if (body !== undefined) { opts.body = body; opts.headers = { 'Content-Type': 'application/json' }; }
        const r = await fetch(settings.api + url, opts);
        if (!r.ok) {
          let msg = 'HTTP ' + r.status;
          try { const j = await r.json(); if (j && j.error) msg = String(j.error); } catch {}
          throw new Error(msg);
        }
        return r;
      };
      if (name === 'ws_list') {
        const full = wsResolve(c, args.path || '');
        const j = await (await call('GET', '/api/ws/list?path=' + encodeURIComponent(full))).json();
        const entries = (j.entries || []).slice().sort((a, b) => (a.dir !== b.dir) ? (a.dir ? -1 : 1) : String(a.path).localeCompare(String(b.path)));
        const head = 'folder ' + full + ' (' + entries.length + ' entries)';
        if (!entries.length) return head + '\n(empty)';
        return head + '\n' + entries.map(e => {
          const rel = String(e.path).startsWith(full + '/') ? e.path.slice(full.length + 1) : e.path;
          return rel + (e.dir ? '/ [dir]' : '  ' + toolBytes(e.size));
        }).join('\n');
      }
      if (name === 'ws_read') {
        const full = wsResolve(c, args.path || '');
        const r = await call('GET', '/api/ws/file?path=' + encodeURIComponent(full));
        const text = await r.text();
        if (r.headers.get('X-Aultrai-Binary') === '1')
          return 'binary file ' + full + ' (' + text.length + ' bytes); not shown as text';
        const MAX = 16 * 1024;
        return text.length > MAX ? text.slice(0, MAX) + '\n\n...truncated (' + MAX + ' of ' + text.length + ' characters)' : text;
      }
      if (name === 'ws_write') {
        if (!args.path) throw new Error('path is required: ws_write needs a relative path (e.g. "index.html") and the full file content');
        const full = wsResolve(c, args.path);
        const content = typeof args.content === 'string' ? args.content : (args.content == null ? '' : String(args.content));
        const j = await (await call('PUT', '/api/ws/file?path=' + encodeURIComponent(full), content)).json().catch(() => ({}));
        const n = (j && typeof j.bytes === 'number') ? j.bytes : content.length;
        if (assistant) {
          assistant.wsWrites = (assistant.wsWrites || 0) + 1;
          assistant.wsNote = assistant.wsWrites + ' file' + (assistant.wsWrites > 1 ? 's' : '') +
                             ' written to chats/' + convIdOf(c) + '/';
        }
        notifyWsChanged(full);
        return 'wrote ' + full + ' (' + n + ' bytes)';
      }
      const full = wsResolve(c, args.path || '');
      if (!args.path) throw new Error('path is required');
      await call('POST', '/api/ws/mkdir?path=' + encodeURIComponent(full));
      notifyWsChanged(full);
      return 'created folder ' + full;
    }
    return 'unknown tool';
  }

  function metricsLine(m) {
    if (!m) return '';
    const tps = (v) => (typeof v === 'number' ? v.toFixed(v < 10 ? 1 : 0) : '–');
    const sec = (v) => (typeof v === 'number' ? (v / 1000).toFixed(2) : '–');
    return '⚡ ' + tps(m.prefill_tps) + ' t/s prefill · ' + tps(m.decode_tps) + ' t/s decode · ttft ' + sec(m.ttft_ms) +
      ' s · ' + m.prompt_tokens + '+' + m.gen_tokens + ' tok';
  }

  // A tool result (a whole web page) must not be poured into the context: it is
  // condensed into a short summary first. The full text stays in the trace panel.
  async function condenseToolResult(name, text) {
    if (!text || text.length < 1200) return text;
    try {
      const res = await fetch(settings.api + '/v1/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: 'x', max_tokens: 360, temperature: 0.2, stream: false, no_think: true,
          messages: [
            { role: 'system', content: 'Zhrň výsledok nástroja pre ďalšie použitie. Max 6 odrážok. Zachovaj čísla, mená, dátumy a URL. Nič si nevymýšľaj, iba zhrň.' },
            { role: 'user', content: 'Nástroj: ' + name + '\n\n' + text.slice(0, 12000) }
          ]
        }),
        signal: ctrl ? ctrl.signal : undefined
      });
      const j = await res.json();
      const s = (j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content) || '';
      if (s.trim()) return s.trim() + '\n\n[plny vystup nastroja je v trace paneli]';
    } catch (e) {
      if (e.name === 'AbortError') throw e;
      /* fall through */
    }
    return text.slice(0, 4000);
  }

  async function toolLoop(c, assistant, el) {
    let lastUser = '';
    for (const m of c.msgs) if (m !== assistant && m.role === 'user') lastUser = m.content || '';
    const tools = enabledTools(lastUser);
    const sk = settings.lang === 'sk';
    const hasWs = tools.some(t => String(t.function.name).startsWith('ws_'));
    const hasWeb = tools.some(t => t.function.name === 'fetch_url' || t.function.name === 'web_search');
    const baseSys = (sk
      ? 'Si slovensky asistent. Vzdy odpovedaj po slovensky, aj ked je kontext alebo historia v anglictine. ' +
        'Bud strucny a konkretny.'
      : 'Answer in the language of the user\'s last message; if it is Slovak, answer in Slovak. Be concise and concrete.');
    const webRule = sk
      ? ' Ak potrebujes aktualne informacie alebo internet, pouzi nastroje fetch_url a web_search.'
      : ' If you need current information or internet access, call fetch_url / web_search.';
    const wsRule = sk
      ? ' Ked pouzivatel poziada o vytvorenie suborov, hry, aplikacie alebo webstranky, MUSIS kazdy subor vytvorit nastrojom ws_write hned po kratkom uvode. Nevkladaj obsah suborov do chatu, neopisuj ich len slovami a na konci jednym riadkom vymenuj zapisane subory.'
      : ' When the user asks you to create files, a game, an app or a website, you MUST create each file with the ws_write tool right away (after a brief intro). Do not paste file contents into the chat and do not merely describe the files; call ws_write with the path and the full content of every file, then end with a one-line list of the files written.';
    const sysText = baseSys + (hasWeb ? webRule : '') + (hasWs ? wsRule : '') + '\n\n' +
      (sk
        ? 'Priklady:\nOtazka: Je jablko zelenina?\nOdpoved: Nie, jablko je ovocie - vyvija sa z kvetu a obsahuje semienka.\n\n' +
          'Otazka: Ake je hlavne mesto Slovenska?\nOdpoved: Hlavne mesto Slovenska je Bratislava.'
        : 'Examples:\nQ: Je jablko zelenina?\nA: Nie, jablko je ovocie - vyvija sa z kvetu a obsahuje semienka.\n\n' +
          'Q: What is the capital of Slovakia?\nA: Bratislava.');
    const msgs = [{ role: 'system', content: sysText }];
    for (const m of c.msgs) {
      if (m === assistant) continue;
      if (m.role === 'assistant' && m.reasoning) msgs.push({ role: 'assistant', content: m.reasoning + '</think>\n\n' + m.content });
      else msgs.push({ role: m.role, content: m.parts ? m.parts : m.content });
    }
    const t0 = performance.now();
    if (!assistant.metrics) delete assistant.metricsAgg;
    let ntok = 0;
    let label = 'preparing…';
    const timer = setInterval(() => {
      if (!assistant.metrics)
        el.querySelector('.meta-line').textContent = label + ' · ' + ((performance.now() - t0) / 1000).toFixed(0) + ' s';
    }, 500);
    // Agent-loop policy lives in web/agent_loop.js (pure, node-tested).
    const A = (typeof AulAgent !== 'undefined') ? AulAgent : null;
    const BUDGET = A ? A.ROUND_BUDGET : 12;
    const seenTools = new Map();   // callKey -> 'ok' | 'error' (only 'ok' blocks)
    let retried = false;
    let proseRetried = false;
    let usedTool = false;
    let salvageTried = false;
    let writeFailed = false, writeRetried = false, lastWriteError = '';
    let finalAnswerPass = false;
    let lastFp = null, lastStatus = 'ok';      // no-progress guard
    let lastToolError = '';
    let verifyRounds = 0;
    let lengthContinuationSent = false;
    let planText = '', planMsg = null;
    // Scratchpad: chats/<id>/.agent/PLAN.md records the request and one line
    // per round so the agent can recover its own state after condensation.
    const planOn = !!(A && A.PLAN_ENABLED && hasWs && wantsFiles(lastUser));
    async function planPut() {
      const full = wsResolve(c, '.agent/PLAN.md');
      const r = await fetch(settings.api + '/api/ws/file?path=' + encodeURIComponent(full), {
        method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: planText, signal: ctrl ? ctrl.signal : undefined
      });
      if (!r.ok) throw new Error('HTTP ' + r.status);
    }
    async function planStart() {
      const dir = wsResolve(c, '.agent');
      const r = await fetch(settings.api + '/api/ws/mkdir?path=' + encodeURIComponent(dir), {
        method: 'POST', signal: ctrl ? ctrl.signal : undefined
      });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      planText = A.planHeader(lastUser);
      await planPut();
      notifyWsChanged(wsResolve(c, '.agent/PLAN.md'));
    }
    function planSync() {
      if (!planText) return;
      const tail = A.planTail(planText, A.PLAN_TAIL);
      if (!tail) return;
      const content = 'Agent scratchpad (' + wsResolve(c, '.agent/PLAN.md') + ', last lines):\n' + tail;
      if (planMsg) planMsg.content = content;
      else { planMsg = { role: 'system', content }; msgs.splice(1, 0, planMsg); }
    }
    async function planRound(round, names, status) {
      if (!planText) return;
      planText += A.planLine(round, names, status) + '\n';
      try { await planPut(); } catch (e) {
        if (e && e.name === 'AbortError') throw e;
        console.warn('agent scratchpad write failed:', e && e.message);
        planText = '';   // stop trying; the loop itself continues
      }
    }
    try {
    if (planOn) {
      try { await planStart(); } catch (e) {
        if (e && e.name === 'AbortError') return;
        console.warn('agent scratchpad disabled:', e && e.message);
        planText = '';
      }
    }
    for (let round = 0; round <= BUDGET; round++) {
      if (!ctrl || ctrl.signal.aborted) return;
      if (round >= BUDGET && !finalAnswerPass) {
        finalAnswerPass = true;
        assistant.content = '';
        assistant.reasoning = '';
        updateTurn(el, assistant);
      }
      label = finalAnswerPass ? 'final answer…' : (round ? 'tool round ' + (round + 1) : 'preparing…');
      $('#hint').textContent = finalAnswerPass ? (sk ? 'zaverecna odpoved…' : 'final answer…')
        : (round ? 'tool round ' + (round + 1) + '…' : '…');
      // With samplingAuto on, omit the sampling fields so the server applies
      // the vendor defaults for the model and thinking mode. Tool-carrying
      // requests always carry the capped temperature; the final answer is a
      // request without tools and keeps the user's setting (the setting itself
      // is never modified).
      const toolRound = tools.length > 0 && !finalAnswerPass;
      if (planOn && planText) planSync();
      const reqBody = {
        model: 'x', messages: msgs,
)HTML"
R"HTML(        max_tokens: toolRound ? toolMaxTokens(settings.maxtok) : settings.maxtok, stream: true,
        no_think: !!settings.nothink
      };
      if (toolRound) { reqBody.tools = tools; reqBody.tool_choice = 'auto'; }
      if (settings.samplingAuto === false || toolRound || finalAnswerPass)
        reqBody.temperature = requestTemperature(settings.temp, toolRound);
      if (settings.samplingAuto === false) {
        reqBody.top_p = settings.topp;
        reqBody.top_k = settings.topk;
      }
      const res = await fetch(settings.api + '/v1/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(reqBody),
        signal: ctrl ? ctrl.signal : undefined
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const reader = res.body.getReader(), dec = new TextDecoder();
      let buf = '', tcs = [], fin = null;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf('\n\n')) >= 0) {
          const block = buf.slice(0, i); buf = buf.slice(i + 2);
          let data = '';
          for (const line of block.split('\n')) if (line.startsWith('data:')) data += line.slice(5).trim();
          if (!data || data === '[DONE]') continue;
          let j; try { j = JSON.parse(data); } catch { continue; }
          // server-side stream errors (e.g. context overflow) arrive without
          // choices; surface them instead of silently ending with an empty bubble
          if (j.error) throw new Error(j.error.message || j.error.code || 'stream error');
          const ch = j.choices && j.choices[0];
          const met = j.aultrai || (ch && ch.delta && ch.delta.aultrai);
          if (met) {
            const agg = accumulateTurnMetrics(assistant.metricsAgg, met);
            assistant.metricsAgg = agg;
            assistant.metrics = { ...met, prompt_tokens: agg.prompt_tokens, gen_tokens: agg.gen_tokens };
            ntok = agg.gen_tokens;
            el.querySelector('.meta-line').textContent = metricsLine(assistant.metrics);
            updateCtx(met);
            pollMetrics(); // refresh the app-bar stats as soon as a round lands
          }
          if (!ch) continue;
          const d = ch.delta || {};
          if (d.reasoning_content) { assistant.reasoning += d.reasoning_content; ntok++; updateTurn(el, assistant); }
          if (d.content) {
            assistant.content += d.content; ntok++;
            const dt = (performance.now() - t0) / 1000;
            $('#hint').textContent = ntok + ' tok · ' + (ntok / dt).toFixed(1) + ' t/s';
            updateTurn(el, assistant);
          }
          if (d.tool_calls) for (const tc of d.tool_calls) {
            ntok++;
            const k = tc.index || 0;
            const cur = tcs[k] || (tcs[k] = { id: '', type: 'function', function: { name: '', arguments: '' } });
            if (tc.id) cur.id = tc.id;
            if (tc.function) {
              if (tc.function.name) cur.function.name = tc.function.name;
              if (tc.function.arguments) cur.function.arguments += tc.function.arguments;
            }
          }
          if (ch.finish_reason) fin = ch.finish_reason;
        }
      }
      tcs = tcs.filter(tc => tc && tc.function && String(tc.function.name || '').trim());
      // finish=length while writing a ws_write: the arguments were cut off.
      // Never execute a truncated write; ask for a complete one instead.
      if (fin === 'length' && toolRound && tcs.length) {
        let truncated = '', kept = [];
        for (const tc of tcs) {
          const fn = (tc.function && tc.function.name) || '';
          if (fn === 'ws_write') {
            let okArgs = true;
            try { JSON.parse((tc.function && tc.function.arguments) || '{}'); } catch { okArgs = false; }
            if (!okArgs) {
              const m = String(tc.function.arguments || '').match(/"path"\s*:\s*"((?:[^"\\]|\\.)*)"/);
              truncated = m ? m[1] : (truncated || 'ws_write');
              continue;
            }
          }
          kept.push(tc);
        }
        tcs = kept;
        if (truncated && !lengthContinuationSent) {
          lengthContinuationSent = true;
          msgs.push({ role: 'user', content: sk
            ? 'Zapis suboru "' + truncated + '" bol preruseny token limitom a nic sa nezapisalo. Posli cely obsah jednym ws_write volanim alebo subor rozdel na viac mensich suborov. Nevkladaj kod do chatu.'
            : 'Your ws_write for "' + truncated + '" was cut off by the token limit; nothing was written. Send the complete file content in one ws_write call, or split the file into several smaller files. Do not paste the code into the chat.' });
          assistant.content = '';
          assistant.reasoning = '';
          updateTurn(el, assistant);
          $('#hint').textContent = sk ? 'dopisujem subor…' : 'continuing the file write…';
          continue;
        }
      }
      if (!tcs.length) {
        const fileReq = hasWs && wantsFiles(lastUser) && !(assistant.wsWrites > 0);
        // A failed ws_write (nothing written) gets exactly one explicit retry
        // with the error spelled out; if that also fails, say so in the chat
        // instead of letting prose pretend a file was written.
        if (!finalAnswerPass && usedTool && hasWs && writeFailed && !(assistant.wsWrites > 0)) {
          if (!writeRetried) {
            writeRetried = true; writeFailed = false;
            msgs.push({ role: 'user', content: sk
              ? 'Volanie ws_write zlyhalo: ' + lastWriteError + '. Nic sa nezapisalo. Zavolaj ws_write znovu s platnou relativnou cestou a uplnym obsahom suboru. Ak uz nemas obsah, odpovedz jednym kratkym riadkom, ze sa nic nezapisalo.'
              : 'The ws_write call failed: ' + lastWriteError + '. Nothing was written. Call ws_write again with a valid relative path and the full file content. If you no longer have the content, answer in one short line that nothing was written.' });
            assistant.content = '';
            assistant.reasoning = '';
            updateTurn(el, assistant);
            $('#hint').textContent = sk ? 'opakujem zapis suboru…' : 'retrying the file write…';
            continue;
          }
          assistant.content = (assistant.content ? assistant.content + '\n\n' : '') + (sk
            ? 'Zapis do pracovneho priestoru zlyhal (' + lastWriteError + ') a nic sa nezapisalo. Zvys max tokens alebo skus znova.'
            : 'The workspace write failed (' + lastWriteError + ') and nothing was written. Raise max tokens or retry.');
          updateTurn(el, assistant);
          return;
        }
        // Workspace verification: a file request is not finished until the
        // conversation workspace holds the output. The agent sees its own
        // workspace state and gets up to VERIFY_ROUNDS corrective rounds.
        if (!finalAnswerPass && toolRound && hasWs && wantsFiles(lastUser)) {
          let v = { ok: true, missing: [] };
          try {
            const r = await fetch(settings.api + '/api/ws/list?path=' + encodeURIComponent(wsResolve(c, '')), {
              signal: ctrl ? ctrl.signal : undefined, cache: 'no-store'
            });
            if (!r.ok) throw new Error('HTTP ' + r.status);
            const j = await r.json();
            if (A) v = A.verifyWorkspace({
              convDir: AulWs.convDir(convIdOf(c)), entries: j.entries || [],
              requested: A.requestedFiles(lastUser), wroteThisTurn: (assistant.wsWrites || 0) > 0
            });
          } catch (e) {
            if (e && e.name === 'AbortError') return;
            console.warn('workspace verification failed:', e && e.message);
          }
          const dec = A ? A.agentNextAction({
            noCall: true, wantsFiles: true, wroteThisTurn: (assistant.wsWrites || 0) > 0,
            workspaceHasFile: v.ok, verifyRounds: verifyRounds, maxVerify: A.VERIFY_ROUNDS
          }) : 'finish';
          if (dec === 'verify') {
            verifyRounds++;
            const missing = (v.missing && v.missing.length) ? v.missing.join(', ') : (sk ? 'ziadny subor' : 'any file');
            msgs.push({ role: 'user', content: sk
              ? 'Kontrola pracovneho priestoru: v chats/' + convIdOf(c) + '/ zatial nie je pozadovany vystup (' + missing + '). Vytvor chybajuce subory nastrojom ws_write s uplnym obsahom, potom odpovedz.'
              : 'Workspace check: the requested output is not in chats/' + convIdOf(c) + '/ yet (missing: ' + missing + '). Create the missing files with ws_write and the full content, then answer.' });
            assistant.content = '';
            assistant.reasoning = '';
            updateTurn(el, assistant);
            $('#hint').textContent = sk ? 'kontrolujem pracovny priestor…' : 'checking the workspace…';
            continue;
          }
        }
        // After at least one tool ran, the no-call round is the answer; run one
        // final pass without tools so it uses the user's own temperature.
        if (!finalAnswerPass && usedTool && tools.length) {
          finalAnswerPass = true;
          assistant.content = '';
          assistant.reasoning = '';
          updateTurn(el, assistant);
          $('#hint').textContent = sk ? 'zaverecna odpoved…' : 'final answer…';
          continue;
        }
        // finish=length with no valid call: the model wrote prose instead of
        // calling a tool. Retry once with a direct instruction, then tell the
        // user instead of pretending the write happened.
        if (fin === 'length' && toolRound) {
          if (!retried) {
            retried = true;
            if (assistant.content) msgs.push({ role: 'assistant', content: assistant.content.slice(-2000) });
            msgs.push({ role: 'user', content: sk
              ? 'Predchadzajuca odpoved narazila na token limit pred zavolanim nastroja. Nevysvetluj a nevkladaj kod. Zavolaj potrebny nastroj hned s kompletnymi argumentmi. Ak uz mas vysledok, odpovedz jednym kratkym riadkom.'
              : 'Your previous reply hit the token limit before calling a tool. Do not explain or paste code. Call the required tool immediately with complete arguments. If you already have the result, answer in one short line.' });
            assistant.content = '';
            assistant.reasoning = '';
            updateTurn(el, assistant);
            $('#hint').textContent = sk ? 'skusam znovu zavolat nastroj…' : 'retrying the tool call…';
            continue;
          }
          const salvaged = (fileReq && !salvageTried) ? await salvageFiles(c, assistant) : 0;
          if (fileReq && !salvageTried) salvageTried = true;
          const msg = salvaged ? '' : hasWs
            ? (sk ? 'Model odpovedal textom a nic nezapisal: odpoved narazila na token limit bez platneho volania nastroja. Zvys max tokens alebo skus znova.'
                  : 'The model answered in prose instead of calling a tool; nothing was written. The reply hit the token limit before a valid tool call. Raise max tokens or retry.')
            : (sk ? 'Model odpovedal textom: odpoved narazila na token limit bez platneho volania nastroja.'
                  : 'The model hit the token limit without making a valid tool call.');
          if (msg) assistant.content = (assistant.content ? assistant.content + '\n\n' : '') + msg;
          updateTurn(el, assistant);
        }
        // finish=stop with prose for a file-creation request: the model
        // answered in chat instead of calling ws_write. Retry once with a
        // direct instruction, then salvage any fenced code blocks; only when
        // that writes nothing is the honest nothing-was-written note added.
        if (toolRound && hasWs && !usedTool && wantsFiles(lastUser) && !(assistant.wsWrites > 0)) {
          if (!proseRetried && !retried && fin !== 'length') {
)HTML"
R"HTML(            proseRetried = true;
            if (assistant.content) msgs.push({ role: 'assistant', content: assistant.content.slice(-2000) });
            msgs.push({ role: 'user', content: sk
              ? 'Predchadzajuca odpoved len opisala alebo vlozila obsah suborov do chatu a nic nezapisala. Teraz pouzi nastroj ws_write: pre kazdy poziadovany subor zavolaj ws_write s relativnou cestou (napr. "index.html") a uplnym obsahom suboru. Nevkladaj kod do chatu.'
              : 'Your previous reply only described or pasted file contents into the chat and nothing was written. Now use the ws_write tool: for every requested file call ws_write with a relative path (e.g. "index.html") and the full file content. Do not paste code into the chat.' });
            assistant.content = '';
            assistant.reasoning = '';
            updateTurn(el, assistant);
            $('#hint').textContent = sk ? 'skusam zapisat subory nastrojom…' : 'retrying with ws_write…';
            continue;
          }
          if (proseRetried) {
            const salvaged = (fileReq && !salvageTried) ? await salvageFiles(c, assistant) : 0;
            if (fileReq && !salvageTried) salvageTried = true;
            if (!salvaged) assistant.content = (assistant.content ? assistant.content + '\n\n' : '') + (sk
              ? 'Model odpovedal textom namiesto volania ws_write; nic sa nezapisalo. Skus znova alebo napis kratku poziadavku na jeden subor.'
              : 'The model answered in prose instead of calling ws_write; nothing was written. Retry, or ask for a single file in a short message.') +
              (assistant.wsSalvageError ? ' (' + assistant.wsSalvageError + ')' : '');
            updateTurn(el, assistant);
          }
        }
        // No prose retry applies (a tool already ran, or the answer is the
        // final pass): still recover a clearly pasted code dump.
        if (fileReq && !salvageTried) {
          salvageTried = true;
          const salvaged = await salvageFiles(c, assistant);
          if (salvaged) updateTurn(el, assistant);
          else if (assistant.wsSalvageError) {
            assistant.content = (assistant.content ? assistant.content + '\n\n' : '') + (sk
              ? 'Zapis vlozeneho kodu zlyhal (' + assistant.wsSalvageError + ') a nic sa neuložilo.'
              : 'Writing the pasted code failed (' + assistant.wsSalvageError + '); nothing was saved.');
            updateTurn(el, assistant);
          }
        }
        return;
      }
      usedTool = true;
      msgs.push({ role: 'assistant', content: assistant.content || '', tool_calls: tcs });
      const roundNames = [];
      let roundError = false, noProgress = false;
      for (const tc of tcs) {
        const tname = (tc.function && tc.function.name) || 'tool';
        const argsText = (tc.function && tc.function.arguments) || '';
        const callKey = tname + '|' + (A ? A.normArgs(argsText) : argsText);
        roundNames.push(tname);
        // Only a call that already SUCCEEDED is blocked. A call whose previous
        // result was an error may be retried (the model self-corrects).
        if (seenTools.get(callKey) === 'ok') {
          msgs.push({ role: 'tool', tool_call_id: tc.id,
                      content: 'This exact call was already made. Use the previous result and answer the user without tools.' });
          continue;
        }
        label = '🔧 ' + tname + '…';
        $('#hint').textContent = label;
        const entry = { name: tname, args: argsText, result: null };
        if (!assistant.toolTrace) assistant.toolTrace = [];
        assistant.toolTrace.push(entry);
        updateTurn(el, assistant);
        let out, status = 'ok';
        try { out = await runTool(tc, c, assistant); } catch (e) {
          if (e.name === 'AbortError') return;
          status = 'error';
          lastToolError = e.message || String(e);
          out = 'tool error: ' + lastToolError;
          if (tname === 'ws_write') { writeFailed = true; lastWriteError = lastToolError; }
        }
        if (!ctrl || ctrl.signal.aborted) return;
        // No-progress guard: the same call failing the same way twice in a
        // row stops the loop; a success resets the fingerprint.
        const fp = A ? A.fingerprint(tname, argsText, status) : '';
        if (A && A.agentNextAction({
          round: round + 1, budget: BUDGET, fingerprint: fp, lastFingerprint: lastFp,
          status: status, lastStatus: lastStatus
        }) === 'stop-no-progress') noProgress = true;
        if (status === 'error') { lastFp = fp; lastStatus = 'error'; roundError = true; }
        else { lastFp = null; lastStatus = 'ok'; }
        seenTools.set(callKey, status);
        entry.result = out.slice(0, 4000);
        updateTurn(el, assistant);
        const forModel = await condenseToolResult(tname, out);
        if (!ctrl || ctrl.signal.aborted) return;
        const toolMsg = { role: 'tool', tool_call_id: tc.id, content: String(out).slice(0, 16000) };
        try { Object.defineProperty(toolMsg, 'condensed', { value: forModel, enumerable: false }); } catch {}
        msgs.push(toolMsg);
      }
      if (planOn && planText) await planRound(round + 1, roundNames, roundError ? 'error' : 'ok');
      if (noProgress) {
        assistant.content = (assistant.content ? assistant.content + '\n\n' : '') + (sk
          ? 'Ten isty nastroj zlyhal dvakrat po sebe s tou istou chybou (' + lastToolError + '). Zastavujem slucku; nic dalsie sa nezapisalo.'
          : 'The same tool call failed twice in a row with the same error (' + lastToolError + '). Stopping the loop; nothing else was written.');
        updateTurn(el, assistant);
        return;
      }
      // Context assembly: keep the full transcript, condense old tool results
      // once the turn exceeds ~60% of the context budget (stored summaries).
      if (A) A.trimMessages(msgs, { budget: ctxLimit || settings.ctx || 32768, ratio: A.CONTEXT_TRIM_RATIO });
      $('#hint').textContent = 'agent round ' + (round + 1) + ' · ' + roundNames.join(', ') + ' · files written: ' + (assistant.wsWrites || 0);
      // next tool round streams a fresh answer into the same bubble
      assistant.content = '';
      assistant.reasoning = '';
      updateTurn(el, assistant);
    }
    if (!assistant.content.trim() && !assistant.reasoning.trim())
      assistant.error = 'The model kept calling tools without answering. Turn tools off or retry.';
    } finally {
      clearInterval(timer);
      el.querySelector('.meta-line').textContent = metricsLine(assistant.metrics);
    }
  }

  async function streamOnce(c, assistant, el) {
    const t0 = performance.now();
    let ntok = 0;
    const body = {
      messages: history(c, assistant),
      n_predict: settings.maxtok,
      no_think: settings.nothink, raw: settings.raw
    };
    // Auto/vendor sampling: omit the fields so the server uses the model row.
    if (settings.samplingAuto === false) {
      body.temp = settings.temp;
      body.top_k = settings.topk;
      body.top_p = settings.topp;
    }
    const res = await fetch(settings.api + '/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: ctrl.signal
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        let ev = 'message', data = '';
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) ev = line.slice(6).trim();
          else if (line.startsWith('data:')) data += line.slice(5).trim();
        }
        if (!data) continue;
        let j; try { j = JSON.parse(data); } catch { continue; }
        if (ev === 'think') { assistant.reasoning += j.t; updateTurn(el, assistant); }
        else if (ev === 'tok') {
          assistant.content += j.t; ntok++; updateTurn(el, assistant);
          const dt = (performance.now() - t0) / 1000;
          $('#hint').textContent = ntok + ' tok · ' + (ntok / dt).toFixed(1) + ' t/s';
        } else if (ev === 'meta') {
          $('#hint').textContent = 'prefill ' + j.prompt_tokens + ' tok…';
        } else if (ev === 'done') {
          el.querySelector('.meta-line').textContent =
            `ttft ${j.ttft_ms.toFixed(0)} ms · prefill ${j.prefill_tps.toFixed(0)} t/s (${j.prompt_tokens} tok) · decode ${j.decode_tps.toFixed(1)} t/s (${j.gen_tokens} tok)`;
          updateCtx(j);
        } else if (ev === 'error') {
          assistant.error = j.error || 'stream error';
          updateTurn(el, assistant);
        }
      }
    }
  }

  async function resumeStop() {
    // Clear a previous stop-all before a new user message starts generating.
    try { await fetch(settings.api + '/api/resume', { method: 'POST' }); } catch {}
  }

  async function send() {
    const raw = $('#input').value.trim();
    const c = current();
    if (loading) { toast(L().modelBusy, true); return; }
    if ((!raw && !attached.length) || busy || !c) return;

    await Promise.all(attached.map(a => a._ready).filter(Boolean));
    const vision = await refreshVision();
    const items = [];
    for (const a of attached) {
      let dataUrl = null;
      if (a.kind === 'image' && vision && a.file) {
        try { dataUrl = await readAttachDataUrl(a.file); } catch { dataUrl = null; }
      }
      items.push({
        name: a.name, type: a.type || '', size: a.size || 0,
        text: a.kind === 'text' ? a.text : null, dataUrl
      });
    }
    const plan = planAttachments(items, !!vision);
    const suffix = plan.blocks.join('\n\n');
    const text = suffix ? (raw ? raw + '\n\n' : '') + suffix : raw;
    const atts = [];
    for (let i = 0; i < attached.length; i++) {
      const a = attached[i];
      atts.push({ name: a.name, thumb: a.url ? await makeThumb(a.url) : null, status: plan.statuses[i] || '' });
    }
    $('#input').value = '';
    autoGrow();
    for (const a of attached) if (a.url) URL.revokeObjectURL(a.url);
    attached = [];
    renderAttach();

    const user = { role: 'user', content: text, display: raw, attach: atts, reasoning: '' };
    if (plan.imageParts.length) {
      // Non-enumerable: carried to the request builders in this session but
      // never persisted into localStorage (base64 can exceed its quota).
      Object.defineProperty(user, 'parts', {
        value: [{ type: 'text', text }, ...plan.imageParts], enumerable: false
      });
    }
    c.msgs.push(user);
    c.title = titleOf(c);
    c.updated = Date.now();
    const assistant = { role: 'assistant', content: '', reasoning: '', toolTrace: [] };
    c.msgs.push(assistant);
    saveChats(); renderList(); renderChat();

    const el = $('#chat').lastElementChild;
    busy = true; $('#send').disabled = true; $('#stop').disabled = false;
    hwAutoStart();
    await resumeStop();
    ctrl = new AbortController();
    if (el) el.classList.add('streaming');

    try {
      if (settings.raw) await streamOnce(c, assistant, el);
      else await toolLoop(c, assistant, el);
    } catch (e) {
      if (e.name !== 'AbortError') assistant.error = e.message || String(e);
    } finally {
      if (!assistant.error && !assistant.content && !assistant.reasoning)
        assistant.error = L().emptyResponse;
      busy = false; $('#send').disabled = loading; $('#stop').disabled = true; ctrl = null;
      hwAutoEnd();
      if (el) el.classList.remove('streaming');
      updateTurn(el, assistant);
      $('#hint').textContent = '';
      c.updated = Date.now();
      saveChats(); renderList();
    }
  }

  function retryAssistant(el) {
    if (busy || loading) return;
    const c = current();
    if (!c || !c.msgs.length) return;
)HTML"
R"HTML(    const assistant = c.msgs[c.msgs.length - 1];
    if (!assistant || assistant.role !== 'assistant') return;
    assistant.content = '';
    assistant.reasoning = '';
    assistant.error = '';
    delete assistant.metrics;
    delete assistant.metricsAgg;
    updateTurn(el, assistant);
    busy = true; $('#send').disabled = true; $('#stop').disabled = false;
    hwAutoStart();
    if (el) el.classList.add('streaming');
    (async () => {
      await resumeStop();
      ctrl = new AbortController();
      try {
        if (settings.raw) await streamOnce(c, assistant, el);
        else await toolLoop(c, assistant, el);
      } catch (e) {
        if (e.name !== 'AbortError') assistant.error = e.message || String(e);
      } finally {
        if (!assistant.error && !assistant.content && !assistant.reasoning)
          assistant.error = L().emptyResponse;
        busy = false; $('#send').disabled = loading; $('#stop').disabled = true; ctrl = null;
        hwAutoEnd();
        if (el) el.classList.remove('streaming');
        updateTurn(el, assistant);
        c.updated = Date.now();
        saveChats(); renderList();
      }
    })();
  }

  /* ---------------------------------------------------------------- settings */
  function updateMaxtokHint() {
    const h = $('#maxtokHint'), inp = $('#maxtok');
    if (!h || !inp) return;
    const want = Number(inp.value);
    const serverCtx = ctxLimit || settings.ctx || 0;
    const over = Number.isFinite(want) && serverCtx > 0 && want > serverCtx;
    h.hidden = !over;
    if (over) h.textContent = L().maxtokGtCtx + ' (' + want + ' > ' + serverCtx + ')';
  }
  const _maxtokEl = $('#maxtok');
  if (_maxtokEl) _maxtokEl.addEventListener('input', updateMaxtokHint);
  function openSettings() {
    $('#api').value = settings.api;
    $('#temp').value = settings.temp;
    $('#topk').value = settings.topk;
    $('#topp').value = settings.topp;
    $('#maxtok').value = settings.maxtok;
    updateMaxtokHint();
    // The switch is labelled "Reasoning": checked = thinking ON.
    $('#nothink').checked = !settings.nothink;
    $('#samplingAuto').checked = settings.samplingAuto !== false;
    syncSamplingInputs();
    $('#raw').checked = !!settings.raw;
    const tl = settings.tools || {};
    $('#toolFetch').checked = !!tl.fetch;
    $('#toolSearch').checked = !!tl.search;
    $('#toolTime').checked = !!tl.time;
    if ($('#searchEngine')) $('#searchEngine').value = ['ddg', 'mojeek', 'searxng', 'custom'].includes(settings.searchEngine) ? settings.searchEngine : 'ddg';
    if ($('#searxngUrl')) $('#searxngUrl').value = settings.searxngUrl || '';
    if ($('#searchCustomUrl')) $('#searchCustomUrl').value = settings.searchCustomUrl || '';
    if ($('#toolScreenshot')) $('#toolScreenshot').checked = settings.screenshot === true;
    $('#anim').checked = settings.anim !== false;
    document.body.classList.toggle('no-anim', settings.anim === false);
    applyTheme();
    $('#modal').classList.add('open');
  }
  $('#settings').onclick = openSettings;
  $('#closeSettings').onclick = () => $('#modal').classList.remove('open');
  $('#modal').onclick = (e) => { if (e.target.id === 'modal') $('#modal').classList.remove('open'); };
  $('#saveSettings').onclick = () => {
    settings = {
      api: ($('#api').value || DEFAULTS.api).replace(/\/+$/, ''),
      temp: +$('#temp').value, topk: +$('#topk').value,
      topp: +$('#topp').value, maxtok: Math.min(100000, Math.max(1, +$('#maxtok').value || 50000)),
      nothink: !$('#nothink').checked, samplingAuto: $('#samplingAuto').checked,
      raw: $('#raw').checked,
      lang: settings.lang,
      anim: $('#anim').checked,
      theme: settings.theme || 'light',
      ctx: settings.ctx,
      weightsRam: settings.weightsRam,
      modelsDir: settings.modelsDir || '',
      searchEngine: ($('#searchEngine') && ['ddg', 'mojeek', 'searxng', 'custom'].includes($('#searchEngine').value)) ? $('#searchEngine').value : 'ddg',
      searxngUrl: $('#searxngUrl') ? $('#searxngUrl').value.trim() : (settings.searxngUrl || ''),
      searchCustomUrl: $('#searchCustomUrl') ? $('#searchCustomUrl').value.trim() : (settings.searchCustomUrl || ''),
      screenshot: $('#toolScreenshot') ? $('#toolScreenshot').checked : settings.screenshot === true,
      tools: { on: settings.tools ? settings.tools.on !== false : true, fetch: $('#toolFetch').checked, search: $('#toolSearch').checked, time: $('#toolTime').checked, files: settings.tools ? settings.tools.files !== false : true }
    };
    document.body.classList.toggle('no-anim', settings.anim === false);
    applyTheme();
    const rkey = modelPath || modelId;
    if (rkey) {
      reasonPrefs[rkey] = !settings.nothink;
      try { localStorage.setItem(LS_REASON, JSON.stringify(reasonPrefs)); } catch {}
    }
    saveSettings();
    $('#modal').classList.remove('open');
    applyI18n(); syncToolsToggle(); loadModels(); pollMetrics();
  };
  $('#samplingAuto').onchange = syncSamplingInputs;
  $('#resetSettings').onclick = () => {
    settings = { ...DEFAULTS, lang: settings.lang }; saveSettings(); applyTheme(); openSettings(); loadModels();
  };
  document.querySelectorAll('#lang [data-lang]').forEach(b => {
    b.onclick = () => {
      if (settings.lang === b.dataset.lang) return;
      settings.lang = b.dataset.lang;
      saveSettings(); applyI18n(); renderList(); renderChat();
      if ($('#modelsModal').classList.contains('open')) { renderModels(); syncConn(); }
      updateLoadBanner(loadInfo);
    };
  });

  /* ---------------------------------------------------------------- models UI */
  $('#openModels').onclick = openModels;
  $('#modelsBtn').onclick = openModels;
  $('#modelName').onclick = openModels;
  $('#sideModel').onclick = openModels;
  $('#pickModel').onclick = async () => {
    if (loading) return;
    const btn = $('#pickModel');
    if (btn) btn.disabled = true;
    try {
      const r = await fetch(settings.api + '/api/pick-model', { method: 'POST' });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || !j.ok) {
        const msg = j.error || ('HTTP ' + r.status);
        if (!/cancel/i.test(msg)) toast(L().pickFailed + ' ' + msg, true);
        return;
      }
      if (j.path) {
        $('#modelPathInput').value = j.path;
        const af = $('#addFilePath');
        if (af) af.value = j.path;
        startLoad(j.path, ctxLimit);
      }
    } catch (e) {
      toast(location.protocol === 'file:' ? L().needServedUi
                                           : L().pickFailed + ' ' + e.message, true);
    } finally {
      if (btn) btn.disabled = false;
    }
  };
  pickPle.onclick = async () => {
    if (loading) return;
    const btn = pickPle;
    if (btn) btn.disabled = true;
    try {
      const r = await fetch(settings.api + '/api/pick-ple', { method: 'POST' });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || !j.ok) {
        const msg = j.error || ('HTTP ' + r.status);
        if (!/cancel/i.test(msg)) toast(L().pickFailed + ' ' + msg, true);
        return;
      }
      if (j.path && plePathInput) plePathInput.value = j.path;
    } catch (e) {
      toast(location.protocol === 'file:' ? L().needServedUi
                                           : L().pickFailed + ' ' + e.message, true);
    } finally {
      if (btn) btn.disabled = false;
    }
  };
  $('#toggleAdvanced').onclick = () => {
    const adv = $('#modelsAdvanced');
    adv.hidden = !adv.hidden;
    if (!adv.hidden) fetchModels(($('#modelsDir').value || '').trim());
  };
  $('#closeModels').onclick = () => $('#modelsModal').classList.remove('open');
  $('#modelsModal').onclick = (e) => { if (e.target.id === 'modelsModal') $('#modelsModal').classList.remove('open'); };
  $('#scanModels').onclick = () => {
    const d = ($('#modelsDir').value || '').trim();
    settings.modelsDir = d; saveSettings();
    fetchModels(d);
  };
  $('#modelsDir').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); $('#scanModels').click(); }
  });
  $('#refreshModels').onclick = () => fetchModels(($('#modelsDir').value || '').trim());
  $('#loadModel').onclick = () => {
    const m = models.find(x => x.path === selectedPath);
    if (m && m.supported && !loading) startLoad(m.path, ctxLimit);
  };
  $('#loadPathModel').onclick = () => {
    const p = ($('#modelPathInput').value || '').trim();
    if (!p) { toast(L().pathRequired, true); return; }
    if (!loading) startLoad(p, ctxLimit);
  };
  $('#modelPathInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); $('#loadPathModel').click(); }
  });

  /* ---------------------------------------------------------- add file / browse */
  function pathDir(p) {
    const s = String(p || '').trim();
    if (!s) return '';
    if (/^[A-Za-z]:[\\/]?$/.test(s)) return s;
    if (/[\\/]$/.test(s)) return s.replace(/[\\/]+$/, '');
    const m = /^(.*)[\\/][^\\/]*$/.exec(s);
    return m ? m[1] : '';
  }
  function setBrowseFile(f) {
    const el = browseTarget === 'draft' ? $('#draftPath') : $('#addFilePath');
    if (el) { el.value = f; el.focus(); }
    if (browseTarget === 'draft') {
      const dn = $('#draftNote');
      if (dn) dn.textContent = L().draftAttached;
    }
    const panel = $('#browsePanel');
    if (panel) panel.hidden = true;
    savePaths();
  }
  function renderBrowse(j) {
    const box = $('#browseList');
    const bp = $('#browsePath');
    if (bp) bp.textContent = j.path || '';
    if (!box) return;
    box.innerHTML = '';
    const dirs = j.dirs || [], files = j.files || [];
    if (!dirs.length && !files.length) {
      box.innerHTML = '<div class="muted-note">' + esc(L().browseEmpty) + '</div>';
      return;
    }
    for (const d of dirs) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'model-card browse-entry';
      b.innerHTML = '<div class="mc-main"><div class="mc-name">📁 ' +
        esc(d.split(/[\\/]/).filter(Boolean).pop() || d) + '</div></div>';
      b.onclick = () => browseTo(d);
      box.appendChild(b);
    }
    for (const f of files) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'model-card browse-entry';
      b.innerHTML = '<div class="mc-main"><div class="mc-name">' +
        esc(f.split(/[\\/]/).filter(Boolean).pop() || f) + '</div></div>';
      b.onclick = () => setBrowseFile(f);
      box.appendChild(b);
    }
  }
  async function browseTo(dir) {
    try {
      const r = await fetch(settings.api + '/api/browse?path=' + encodeURIComponent(dir || ''), { cache: 'no-store' });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) { toast(L().browseError + ' ' + (j.error || ('HTTP ' + r.status)), true); return; }
      browseDir = j.path || dir || '';
      savePaths();
      renderBrowse(j);
    } catch (e) {
      toast(L().browseError + ' ' + e.message, true);
    }
  }
  function openBrowse(target) {
    browseTarget = target;
    const el = target === 'draft' ? $('#draftPath') : $('#addFilePath');
    const start = (el && el.value.trim()) || browseDir || settings.modelsDir || modelsDir || '';
    const panel = $('#browsePanel');
    if (panel) panel.hidden = false;
    browseTo(/\.gguf$/i.test(start) ? pathDir(start) : start);
  }
  function restorePaths() {
    const af = $('#addFilePath'), dp = $('#draftPath'), mp = $('#modelPathInput');
    if (af && lastModelPath) af.value = lastModelPath;
    if (mp && lastModelPath) mp.value = lastModelPath;
    if (dp && lastDraftPath) dp.value = lastDraftPath;
    if (af && lastModelPath) { const p = $('#addFilePanel'); if (p) p.hidden = false; }
    const dn = $('#draftNote');
    if (dn) dn.textContent = lastDraftPath ? L().draftAttached : L().draftHint;
  }
  $('#addFileToggle').onclick = () => {
    const p = $('#addFilePanel');
    if (!p) return;
    p.hidden = !p.hidden;
    if (!p.hidden) $('#addFilePath').focus();
    savePaths();
  };
)HTML"
R"HTML(  $('#addFileLoad').onclick = () => {
    const p = ($('#addFilePath').value || '').trim();
    if (!p) { toast(L().pathRequired, true); return; }
    if (!loading) startLoad(p, ctxLimit);
  };
  $('#addFilePath').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); $('#addFileLoad').click(); }
  });
  $('#addFileBrowse').onclick = () => openBrowse('model');
  $('#draftBrowse').onclick = () => openBrowse('draft');
  $('#browseClose').onclick = () => { const p = $('#browsePanel'); if (p) p.hidden = true; };
  $('#browseUp').onclick = () => {
    const up = pathDir(browseDir);
    if (up && up !== browseDir) browseTo(up);
  };
  $('#draftPath').addEventListener('input', () => {
    const dn = $('#draftNote');
    if (dn) dn.textContent = $('#draftPath').value.trim() ? L().draftAttached : L().draftHint;
  });

  document.addEventListener('click', async (e) => {
    const b = e.target.closest('.copy');
    if (!b) return;
    const input = document.getElementById(b.dataset.copy || '');
    if (!input) return;
    const text = input.value;
    try { await navigator.clipboard.writeText(text); }
    catch {
      input.select();
      try { document.execCommand('copy'); } catch {}
    }
    const old = b.textContent;
    b.textContent = L().copied;
    setTimeout(() => { b.textContent = old; }, 1200);
  });

  const apiChipEl = $('#apiChip');
  if (apiChipEl) apiChipEl.onclick = async () => {
    const url = apiChipEl.dataset.url || '';
    if (!url) return;
    try { await navigator.clipboard.writeText(url); }
    catch {
      const ta = document.createElement('textarea');
      ta.value = url; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); } catch {}
      ta.remove();
    }
    toast(L().copied + ': ' + url);
  };

  /* ---------------------------------------------------------------- misc */
  function autoGrow() {
    const t = $('#input');
    t.style.height = 'auto';
    t.style.height = Math.min(220, t.scrollHeight) + 'px';
  }
  $('#input').addEventListener('input', autoGrow);
  $('#input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
  });
  $('#send').onclick = send;
  $('#newchat').onclick = newChat;
  $('#chatSearch').addEventListener('input', (e) => {
    chatQuery = e.target.value || '';
    renderList();
  });
  $('#chatSearch').addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.target.value = '';
      chatQuery = '';
      renderList();
    }
  });
  $('#stop').onclick = () => {
    fetch(settings.api + '/api/stop', { method: 'POST' }).catch(() => {});
    if (ctrl) ctrl.abort();
  };
  $('#menu').onclick = () => document.querySelector('.side').classList.toggle('open');

  /* sidebar collapse to a slim rail */
  const sideEl = document.querySelector('.side');
  const SIDE_KEY = 'aultrai_side_collapsed_v1';
  function setSideCollapsed(on) {
    sideEl.classList.toggle('collapsed', on);
    const t = $('#sideToggle');
    if (t) {
      t.title = on ? 'Rozbaliť panel' : 'Zbaliť panel';
      t.setAttribute('aria-expanded', on ? 'false' : 'true');
    }
    try { localStorage.setItem(SIDE_KEY, on ? '1' : '0'); } catch {}
  }
  try { if (localStorage.getItem(SIDE_KEY) === '1') sideEl.classList.add('collapsed'); } catch {}
  $('#sideToggle').onclick = () => setSideCollapsed(!sideEl.classList.contains('collapsed'));
  $('#railNew').onclick = () => $('#newchat').click();
  $('#railSearch').onclick = () => {
    setSideCollapsed(false);
    setTimeout(() => $('#chatSearch').focus(), 60);
  };
  $('#railApi').onclick = () => $('#apiChip').click();
  $('#railSettings').onclick = () => $('#settings').click();

  /* ---------------- HW X-Ray pane ---------------- */
  // The inspector is a standalone page served from web/. It runs its demo
  // (simulation) mode by default; its own LIVE button can poll /metrics.
  // Preference: 'auto' (open only while generating) | 'open' | 'closed'.
  const HW_KEY = 'aultrai_hw_pref_v1', HW_H_KEY = 'aultrai_hw_h_v1', HW_DEV_KEY = 'aultrai_hw_device_v1';
  let hwPref = 'auto';
  try { hwPref = localStorage.getItem(HW_KEY) || 'auto'; } catch {}
  if (!['auto', 'open', 'closed'].includes(hwPref)) hwPref = 'auto';
  let hwAutoOpened = false;
  function hwDevice() {
    const el = $('#hwDevice');
    if (el && el.value) return el.value;
    try { return localStorage.getItem(HW_DEV_KEY) || 'um790_pro'; } catch { return 'um790_pro'; }
  }
  function hwInspectorUrl() {
    const base = String(settings.api || location.origin || '').replace(/\/+$/, '');
    return base + '/aultrai_3d_silicon_hardware_x_ray_inspector.html?live=1&hw=' +
      encodeURIComponent(hwDevice()) + '&metrics=' + encodeURIComponent(base + '/metrics');
  }
  function hwEnsureSrc(force) {
    const f = $('#hwFrame');
    if (!f) return;
    if (force || !f.getAttribute('src')) f.src = hwInspectorUrl();
  }
  function hwSetOpen(open, opts) {
    const pane = $('#hwPane'), splitter = $('#hwSplitter'), btn = $('#hwBtn');
    if (!pane) return;
    if (open) {
      hwEnsureSrc();
      pane.hidden = false;
      try { const h = Number(localStorage.getItem(HW_H_KEY) || 0); if (h > 0) pane.style.height = h + 'px'; } catch {}
    } else {
      pane.hidden = true;
    }
    if (splitter) splitter.hidden = !open;
    if (btn) btn.setAttribute('aria-pressed', open ? 'true' : 'false');
    if (opts && opts.persist) {
      hwPref = open ? 'open' : 'closed';
      try { localStorage.setItem(HW_KEY, hwPref); } catch {}
    }
    if (opts && opts.auto) hwAutoOpened = open;
  }
  function hwAutoStart() {
    if (hwPref !== 'auto') return;
    const pane = $('#hwPane');
    if (pane && pane.hidden) { hwSetOpen(true); hwAutoOpened = true; }
  }
  function hwAutoEnd() {
    if (hwPref === 'auto' && hwAutoOpened) { hwSetOpen(false); hwAutoOpened = false; }
  }
  const hwBtn = $('#hwBtn');
  if (hwBtn) hwBtn.onclick = () => {
    const pane = $('#hwPane');
    hwSetOpen(!pane || pane.hidden, { persist: true });
  };
  const hwClose = $('#hwClose');
  if (hwClose) hwClose.onclick = () => hwSetOpen(false, { persist: true });
  const hwReload = $('#hwReload');
  if (hwReload) hwReload.onclick = () => hwEnsureSrc(true);
  const hwDeviceSel = $('#hwDevice');
  if (hwDeviceSel) {
    try { const d = localStorage.getItem(HW_DEV_KEY); if (d) hwDeviceSel.value = d; } catch {}
    hwDeviceSel.onchange = () => {
      try { localStorage.setItem(HW_DEV_KEY, hwDeviceSel.value); } catch {}
      hwEnsureSrc(true); // reload the inspector with the chosen device
    };
  }
  const hwSplitter = $('#hwSplitter');
  if (hwSplitter) {
    let hwDrag = false, hwY = 0, hwH = 0;
    hwSplitter.addEventListener('pointerdown', (e) => {
      const pane = $('#hwPane');
      if (!pane || pane.hidden) return;
      hwDrag = true; hwY = e.clientY; hwH = pane.getBoundingClientRect().height;
      hwSplitter.classList.add('drag'); hwSplitter.setPointerCapture(e.pointerId);
      document.body.classList.add('hw-resizing');
    });
    hwSplitter.addEventListener('pointermove', (e) => {
      if (!hwDrag) return;
      const pane = $('#hwPane');
      const max = Math.max(120, $('#chat') ? $('#chat').getBoundingClientRect().height + hwH - 160 : hwH + 400);
      const h = Math.max(120, Math.min(max, hwH + e.clientY - hwY));
      pane.style.height = h + 'px';
    });
    const hwEnd = () => {
      if (!hwDrag) return;
      hwDrag = false; hwSplitter.classList.remove('drag');
      document.body.classList.remove('hw-resizing');
      const pane = $('#hwPane');
      try { if (pane) localStorage.setItem(HW_H_KEY, String(Math.round(pane.getBoundingClientRect().height))); } catch {}
    };
    hwSplitter.addEventListener('pointerup', hwEnd);
    hwSplitter.addEventListener('pointercancel', hwEnd);
  }
  if (hwPref === 'open') hwSetOpen(true);

  /* boot */
  // Small surface for the optional panels (schedules.js, loaded after this).
  window.AulApp = {
    $: $,
    toast: toast,
    apiRoot: () => (settings.api || '').replace(/\/+$/, ''),
    lang: () => settings.lang
  };
  if (!chats.length) newChat();
  else { renderList(); renderChat(); }
  applyI18n();
  restorePaths();
  document.body.classList.toggle('no-anim', settings.anim === false);
  applyTheme();
  if (location.protocol === 'file:') detectStaticServer().then(loadModels);
  else loadModels();
  pollMetrics(); setInterval(pollMetrics, 2500);
  setInterval(loadModels, 5000);
  if (qs.get('models') === '1') setTimeout(openModels, 400);
})();

</script>
<script>
/* Scheduled tasks panel (settings sheet).
 *
 * The scheduler lives in the aultrai server: a task runs even with this window
 * closed, as long as the server is up and a model is loaded. This file only
 * talks to /api/schedules* and renders the list/editor; the pure helpers
 * (cronSummary, buildCron, validateTask, daysLabel) are exported for
 * tests/web/schedules_test.mjs.
 */
(function (root) {
  'use strict';

  const DAY_NAMES = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
  const DAY_ORDER = [1, 2, 3, 4, 5, 6, 0]; // Monday first in the picker

  function daysLabel(days) {
    if (!Array.isArray(days) || !days.length || days.length === 7) return 'every day';
    const has = (d) => days.indexOf(d) >= 0;
    if (days.length === 5 && [1, 2, 3, 4, 5].every(has)) return 'Mon-Fri';
    if (days.length === 2 && has(0) && has(6)) return 'weekends';
    return days.slice().sort((a, b) => a - b).map((d) => DAY_NAMES[d] || '?').join(', ');
  }

  function cronSummary(cron) {
    const c = cron || {};
    if (c.every_minutes) return 'every ' + c.every_minutes + ' min';
    if (c.once) return 'once at ' + c.once;
    return daysLabel(c.days) + ' at ' + (c.at || '??:??');
  }

  function pad2(n) { return (n < 10 ? '0' : '') + n; }

  // Form values -> the cron object the server stores.
  function buildCron(form) {
    const f = form || {};
    if (f.kind === 'every') {
      const n = Math.round(Number(f.every));
      return { every_minutes: Math.max(1, Math.min(10080, n || 60)) };
    }
    if (f.kind === 'once') return { once: String(f.once || '').replace('T', ' ').slice(0, 16) };
    const c = { at: /^\d{2}:\d{2}$/.test(String(f.at)) ? String(f.at) : '07:00' };
    if (Array.isArray(f.days) && f.days.length > 0 && f.days.length < 7) c.days = f.days.slice();
    return c;
  }

  // Returns an error string, or '' when the task can be sent.
  function validateTask(t) {
    if (!t || typeof t !== 'object') return 'task must be an object';
    if (!String(t.name || '').trim()) return 'name is required';
    if (!String(t.prompt || '').trim()) return 'prompt is required';
    const c = t.cron || {};
    if (c.every_minutes != null) {
      const n = Number(c.every_minutes);
      if (!(n >= 1 && n <= 10080)) return 'every N minutes must be 1..10080';
      return '';
    }
    if ('once' in c) {
      if (!/^\d{4}-\d{2}-\d{2} [0-2]\d:[0-5]\d$/.test(c.once)) return 'once needs a date and time';
      return '';
    }
    if (!/^([01]\d|2[0-3]):[0-5]\d$/.test(String(c.at || ''))) return 'time must be HH:MM';
    if (Array.isArray(c.days))
      for (const d of c.days) if (!(d >= 0 && d <= 6)) return 'days must be 0..6';
    return '';
  }

  const api = { DAY_NAMES, DAY_ORDER, daysLabel, cronSummary, buildCron, validateTask };
  root.AulSched = api;
  if (typeof document === 'undefined') return; // node test: helpers only

  const $ = (s) => document.querySelector(s);
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  };
  const apiRoot = () =>
    root.AulApp && root.AulApp.apiRoot ? root.AulApp.apiRoot()
      : (location.protocol === 'http:' || location.protocol === 'https:' ? location.origin : '');
  const toast = (m, bad) => {
)HTML"
R"HTML(    if (root.AulApp && root.AulApp.toast) return root.AulApp.toast(m, bad);
  };

  let tasks = [];
  let server = {};
  let editing = null; // task id being edited, '' for a new task, null for closed
  let pollTimer = null;

  async function call(path, opts) {
    const o = opts || {};
    if (o.body) {
      o.headers = { 'Content-Type': 'application/json' };
      o.body = JSON.stringify(o.body);
    }
    const r = await fetch(apiRoot() + path, o);
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || 'HTTP ' + r.status);
    return j;
  }

  async function refresh() {
    const list = $('#schedList');
    if (!list) return;
    try {
      const j = await call('/api/schedules');
      tasks = Array.isArray(j.tasks) ? j.tasks : [];
      server = j.server || {};
      renderStatus();
      renderList();
    } catch (e) {
      list.innerHTML = '';
      list.appendChild(el('div', 'muted-note bad-note', 'Cannot reach the server: ' + e.message));
      const st = $('#schedStatus');
      if (st) st.textContent = 'Start the aultrai server to manage scheduled tasks.';
    }
  }

  function renderStatus() {
    const st = $('#schedStatus');
    if (!st) return;
    st.classList.remove('bad-note');
    if (server.scheduler === false) {
      st.textContent = 'Scheduler is not running - restart the server.';
      st.classList.add('bad-note');
    } else if (server.loading) {
      st.textContent = 'Model is loading… tasks wait for it.';
    } else if (!server.model_loaded) {
      st.textContent = 'No model loaded - due tasks are marked "missed". Load a model in Models.';
      st.classList.add('bad-note');
    } else {
      st.textContent = 'Server running · model: ' + (server.model || 'loaded') + ' · tasks run even when this window is closed.';
    }
  }

  function statusChip(t) {
    const s = String(t.last_status || '');
    if (!s) return el('span', 'sched-badge idle', 'never ran');
    const cls = s === 'ok' ? 'ok' : (s === 'running' ? 'running' : 'bad');
    const when = t.last_run ? ' · ' + t.last_run : '';
    const ms = t.last_ms ? ' · ' + Math.round(t.last_ms) + ' ms' : '';
    return el('span', 'sched-badge ' + cls, s + when + ms);
  }

  function renderList() {
    const list = $('#schedList');
    if (!list) return;
    list.innerHTML = '';
    if (!tasks.length) {
      list.appendChild(el('div', 'muted-note', 'No scheduled tasks yet.'));
      return;
    }
    for (const t of tasks) {
      const card = el('div', 'sched-item');
      card.dataset.id = t.id;
      const head = el('div', 'sched-item-head');
      const tog = el('label', 'switch sched-toggle');
      const cb = el('input');
      cb.type = 'checkbox';
      cb.checked = t.enabled !== false;
      cb.dataset.act = 'toggle';
      tog.appendChild(cb);
      tog.appendChild(el('span', 'sched-name', t.name || t.id));
      head.appendChild(tog);
      head.appendChild(el('span', 'chip ghost', cronSummary(t.cron)));
      head.appendChild(statusChip(t));
      card.appendChild(head);
      card.appendChild(el('div', 'sched-prompt', t.prompt || ''));
      const acts = el('div', 'sched-item-actions');
      for (const [act, label] of [['run', 'Run now'], ['edit', 'Edit'], ['last', 'Last output'], ['del', 'Delete']]) {
        const b = el('button', 'ghost sched-btn', label);
        b.dataset.act = act;
        acts.appendChild(b);
      }
      acts.appendChild(el('span', 'muted-note sched-flags',
        (t.tools === false ? 'tools off' : 'tools on') +
        (t.mcp === false ? ' · mcp off' : ' · mcp on')));
      card.appendChild(acts);
      const out = el('pre', 'sched-out');
      out.hidden = true;
      card.appendChild(out);
      list.appendChild(card);
    }
  }

  function bindList() {
    const list = $('#schedList');
    if (!list) return;
    list.addEventListener('change', async (e) => {
      const cb = e.target;
      if (!cb || cb.dataset.act !== 'toggle') return;
      const id = cb.closest('.sched-item').dataset.id;
      cb.disabled = true;
      try {
        await call('/api/schedules/' + encodeURIComponent(id), { method: 'PUT', body: { enabled: cb.checked } });
        toast('Task ' + (cb.checked ? 'enabled' : 'disabled'));
        refresh();
      } catch (err) {
        cb.checked = !cb.checked;
        toast(err.message, true);
      } finally {
        cb.disabled = false;
      }
    });
    list.addEventListener('click', async (e) => {
      const b = e.target.closest('button[data-act]');
      if (!b) return;
      const card = b.closest('.sched-item');
      const id = card.dataset.id;
      const t = tasks.find((x) => x.id === id);
      const act = b.dataset.act;
      if (act === 'edit') return openEditor(t || null);
      if (act === 'del') {
        if (!confirm('Delete scheduled task "' + (t ? t.name : id) + '"?')) return;
        try {
          await call('/api/schedules/' + encodeURIComponent(id), { method: 'DELETE' });
          toast('Task deleted');
          refresh();
        } catch (err) {
          toast(err.message, true);
        }
        return;
      }
      if (act === 'run') {
        try {
          const before = t ? t.last_run : '';
          await call('/api/schedules/' + encodeURIComponent(id) + '/run', { method: 'POST' });
          toast('Task queued - it runs on the server');
          watchRun(id, before, card);
        } catch (err) {
          toast(err.message, true);
        }
        return;
      }
      if (act === 'last') return showLast(id, card);
    });
  }

  function watchRun(id, before, card) {
    const out = card.querySelector('.sched-out');
    let n = 0;
    clearInterval(pollTimer);
    pollTimer = setInterval(async () => {
      n++;
      try {
        const j = await call('/api/schedules/' + encodeURIComponent(id) + '/last');
        // The claim writes last_run with status "running"; wait for a final one.
        if (j.last_status === 'running') return;
        if (j.last_run && j.last_run !== before) {
          clearInterval(pollTimer);
          pollTimer = null;
          if (out) {
            out.hidden = false;
            out.textContent = j.output || ('status: ' + j.last_status + (j.last_status === 'missed' ? ' (no model loaded or engine busy)' : ''));
          }
          refresh();
        }
      } catch (_) {
        /* keep polling */
      }
      if (n > 60) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    }, 3000);
  }

  async function showLast(id, card) {
    const out = card.querySelector('.sched-out');
    try {
      const j = await call('/api/schedules/' + encodeURIComponent(id) + '/last');
      out.hidden = false;
      out.textContent = j.output || ('No output yet. status: ' + (j.last_status || 'never ran') +
        (j.last_status === 'missed' ? ' (no model loaded, or the engine was busy for over 10 minutes)' : ''));
    } catch (err) {
      toast(err.message, true);
    }
  }

  // ---------------------------------------------------------------- editor --
  function dayPicker(days) {
    const box = $('#schedDays');
    if (!box) return;
    box.innerHTML = '';
    for (const d of DAY_ORDER) {
      const lab = el('label', 'sched-day');
      const cb = el('input');
      cb.type = 'checkbox';
      cb.value = String(d);
      cb.checked = Array.isArray(days) ? days.indexOf(d) >= 0 : true;
      cb.dataset.day = String(d);
      lab.appendChild(cb);
      lab.appendChild(el('span', null, DAY_NAMES[d]));
      box.appendChild(lab);
    }
  }

  function syncKind() {
    const kind = $('#schedKind').value;
    $('#schedDailyRow').hidden = kind !== 'daily';
    $('#schedEveryRow').hidden = kind !== 'every';
    $('#schedOnceRow').hidden = kind !== 'once';
  }

  function openEditor(t) {
    editing = t ? t.id : '';
    $('#schedEditor').hidden = false;
    $('#schedName').value = t ? t.name || '' : '';
    $('#schedPrompt').value = t ? t.prompt || '' : '';
    const cron = (t && t.cron) || {};
    const kind = cron.every_minutes ? 'every' : (cron.once ? 'once' : 'daily');
    $('#schedKind').value = kind;
    $('#schedAt').value = cron.at || '07:00';
    $('#schedEvery').value = String(cron.every_minutes || 60);
    $('#schedOnce').value = cron.once ? cron.once.replace(' ', 'T') : '';
    dayPicker(cron.days);
    $('#schedTools').checked = t ? t.tools !== false : true;
    $('#schedMcp').checked = t ? t.mcp !== false : true;
    $('#schedConv').value = t ? t.conv || '' : 'scheduled';
    $('#schedEnabled').checked = t ? t.enabled !== false : true;
    $('#schedEditorHint').textContent = editing
      ? 'Editing ' + (t.name || t.id) + ' - the run history is kept.'
      : 'The task runs on the server: keep the server running with a loaded model.';
    syncKind();
    $('#schedEditor').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }

  function closeEditor() {
    editing = null;
    $('#schedEditor').hidden = true;
  }

  function formTask() {
    const days = Array.from(document.querySelectorAll('#schedDays input[data-day]:checked'))
      .map((c) => Number(c.dataset.day));
    const t = {
      name: $('#schedName').value.trim(),
      prompt: $('#schedPrompt').value,
      cron: buildCron({
        kind: $('#schedKind').value,
        at: $('#schedAt').value,
        days,
        every: $('#schedEvery').value,
        once: $('#schedOnce').value
      }),
      tools: $('#schedTools').checked,
      mcp: $('#schedMcp').checked,
      conv: $('#schedConv').value.trim() || 'scheduled',
      enabled: $('#schedEnabled').checked
    };
    return t;
  }

  async function saveEditor() {
    const t = formTask();
    const bad = validateTask(t);
    const hint = $('#schedEditorHint');
    if (bad) {
      hint.textContent = bad;
      hint.classList.add('bad-note');
      return;
    }
    hint.classList.remove('bad-note');
    try {
      if (editing) await call('/api/schedules/' + encodeURIComponent(editing), { method: 'PUT', body: t });
      else await call('/api/schedules', { method: 'POST', body: t });
      toast(editing ? 'Task saved' : 'Task created');
      closeEditor();
      refresh();
    } catch (e) {
      hint.textContent = e.message;
      hint.classList.add('bad-note');
    }
  }

  function init() {
    if (!$('#schedList')) return;
    bindList();
    $('#schedAdd').onclick = () => openEditor(null);
    $('#schedRefresh').onclick = refresh;
    $('#schedCancel').onclick = closeEditor;
    $('#schedSave').onclick = saveEditor;
    $('#schedKind').onchange = syncKind;
    const gear = $('#settings');
    if (gear) gear.addEventListener('click', refresh);
    refresh();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})(typeof window !== 'undefined' ? window : globalThis);

</script>
<script>
/* Aultrai tools panel: server profile sync, workspace files and MCP servers.
 * Loaded after app.js. Vanilla JS; all UI is built here so no CSS/HTML edits
 * are needed beyond the single script tag.
 */
(() => {
  'use strict';
  const PROFILE_KEYS = ['aultrai_web_chats_v1', 'aultrai_web_settings_v1', 'aultrai_web_paths_v1', 'aultrai_reason_v1', 'aultrai_side_collapsed_v1'];
  const APPLIED = 'aultrai_profile_applied';
  const TEXT_EXT = /\.(txt|md|markdown|json|jsonc|js|mjs|cjs|ts|tsx|jsx|css|scss|html?|xml|svg|ya?ml|toml|ini|cfg|conf|c|cc|cpp|cxx|h|hpp|cs|rs|go|py|sh|bash|bat|ps1|log|csv|sql|vue|lua|rb|php|swift|kt)$/i;
  const $ = (s, r) => (r || document).querySelector(s);
  const esc = (window.AulRender && window.AulRender.esc) || ((s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])));
  const enc = encodeURIComponent;
  let profile = null, profileBad = false, lastPushed = null, chain = Promise.resolve();
  let wsPath = '', wsRoot = '', wsUsage = 0, wsTrash = false;
  let mcpTools = [], editingId = null;

)HTML"
R"HTML(  function enqueue(fn) { const p = chain.then(fn, () => fn()); chain = p.catch(() => {}); return p; }
  function unsupported(e) { return !!(e && e.unsupported); }
  function mcpError(e) {
    if (e && e.status === 403) return 'MCP is disabled for this bind; restart with --allow-mcp or use localhost';
    return unsupported(e) ? 'server build does not support this yet' : ((e && e.message) || String(e));
  }
  function has(o, k) { return Object.prototype.hasOwnProperty.call(o, k); }
  function apiRoot() {
    let s = {};
    try { s = JSON.parse(localStorage.getItem('aultrai_web_settings_v1') || '{}') || {}; } catch (e) {}
    let raw = s.api || ((location.protocol === 'http:' || location.protocol === 'https:') ? location.origin : 'http://127.0.0.1:8080');
    raw = String(raw).replace(/\/+$/, '');
    if (/\/v1$/.test(raw)) raw = raw.slice(0, -3);
    return raw;
  }
  async function req(path, opts) {
    let r;
    try { r = await fetch(apiRoot() + path, opts || {}); } catch (e) { throw new Error('Cannot reach the server'); }
    if (r.status === 404 || r.status === 405) { const e = new Error('server build does not support this yet'); e.unsupported = true; throw e; }
    return r;
  }
  async function errText(r) {
    try {
      const t = await r.text();
      try { const j = JSON.parse(t); if (j && j.error) return j.error; } catch (e) {}
      return t || ('HTTP ' + r.status);
    } catch (e) { return 'HTTP ' + r.status; }
  }
  async function getJSON(path, opts) {
    const r = await req(path, Object.assign({ cache: 'no-store' }, opts || {}));
    if (!r.ok) { const e = new Error(await errText(r)); e.status = r.status; throw e; }
    return r.json();
  }
  function toast(msg, bad) {
    const el = $('#toast');
    if (!el) return;
    el.textContent = msg; el.classList.toggle('bad', !!bad); el.classList.add('show');
    clearTimeout(toast._t); toast._t = setTimeout(() => el.classList.remove('show'), 2800);
  }

  /* ------------------------------------------------------------- profile */
  function status(mode, note) {
    const el = $('#extProfile');
    if (!el) return;
    const labels = { saved: 'Profile: saved', syncing: 'Profile: syncing…', offline: 'Profile: offline', off: 'Profile: not available' };
    el.textContent = labels[mode] || ('Profile: ' + mode); el.dataset.mode = mode; el.title = note || '';
  }
  function snapshot() {
    const o = {};
    for (const k of PROFILE_KEYS) {
      const raw = localStorage.getItem(k);
      if (raw == null) continue;
      try { o[k] = JSON.parse(raw); } catch (e) {}
    }
    return o;
  }
  function subset(j) { const p = {}; for (const k of PROFILE_KEYS) if (has(j, k)) p[k] = j[k]; return p; }
  function applyProfile(j) {
    let changed = false;
    for (const k of PROFILE_KEYS) if (has(j, k) && localStorage.getItem(k) !== JSON.stringify(j[k])) changed = true;
    if (!changed) return false;
    for (const k of PROFILE_KEYS) if (has(j, k)) localStorage.setItem(k, JSON.stringify(j[k]));
    if (!sessionStorage.getItem(APPLIED)) { sessionStorage.setItem(APPLIED, '1'); location.reload(); return true; }
    return false;
  }
  async function ensureProfile(force) {
    if (profile && !force) return profile;
    const r = await req('/api/profile', { cache: 'no-store' });
    if (!r.ok) throw new Error(await errText(r));
    const j = await r.json();
    if (!j || typeof j !== 'object') throw new Error('bad profile');
    profile = j; profileBad = false;
    return j;
  }
  async function initProfile() {
    try {
      const j = await ensureProfile();
      if (applyProfile(j)) return;
      lastPushed = JSON.stringify(subset(j)); status('saved');
      if (JSON.stringify(snapshot()) !== lastPushed) push();
    } catch (e) { status(unsupported(e) ? 'off' : 'offline', e.message); }
    setInterval(() => push(), 5000);
    document.addEventListener('visibilitychange', () => push());
    window.addEventListener('beforeunload', () => push(true));
  }
  async function push(keepalive) {
    if (profileBad) return;
    const snap = snapshot(), str = JSON.stringify(snap);
    if (str === lastPushed) return;
    status('syncing');
    try {
      await enqueue(async () => {
        if (!profile) await ensureProfile();
        for (let attempt = 0; attempt < 2; attempt++) {
          const doc = Object.assign({}, profile, snap);
          const r = await req('/api/profile', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(doc), keepalive: !!keepalive });
          if (r.status === 409) { await ensureProfile(true); continue; }
          if (!r.ok) throw new Error(await errText(r));
          const j = await r.json().catch(() => ({}));
          doc.rev = (j && j.rev != null) ? j.rev : ((Number(doc.rev) || 0) + 1);
          profile = doc; lastPushed = str; status('saved'); return;
        }
        throw new Error('profile revision conflict');
      });
    } catch (e) {
      if (unsupported(e)) { profileBad = true; status('off', e.message); } else status('offline', e.message);
    }
  }
  function mutateProfile(fn) {
    return enqueue(async () => {
      for (let attempt = 0; attempt < 2; attempt++) {
        await ensureProfile(true);
        const doc = JSON.parse(JSON.stringify(profile));
        fn(doc);
        const r = await req('/api/profile', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(doc) });
        if (r.status === 409) continue;
        if (!r.ok) throw new Error(await errText(r));
        const j = await r.json().catch(() => ({}));
        doc.rev = (j && j.rev != null) ? j.rev : ((Number(doc.rev) || 0) + 1);
        profile = doc;
        return doc;
      }
      throw new Error('profile revision conflict — try again');
    });
  }

  /* ----------------------------------------------------------------- CSS */
  function injectCSS() {
    if ($('#extStyle')) return;
    const s = document.createElement('style');
    s.id = 'extStyle';
    s.textContent = `
#toolsBtn{display:inline-flex;align-items:center;justify-content:center;padding:5px 8px} #toolsBtn svg{display:block}
.ext-modal{position:fixed;inset:0;z-index:70;background:rgba(9,14,20,.38);backdrop-filter:blur(6px);display:none;place-items:center;padding:20px} .ext-modal.open{display:grid} .ext-on-top{z-index:80}
.ext-sheet{width:min(920px,97vw);max-height:92vh;display:flex;flex-direction:column;background:var(--panel);color:var(--ink);border-radius:20px;box-shadow:0 30px 80px rgba(9,14,20,.3);padding:18px 20px;overflow:hidden}
.ext-head{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-bottom:12px} .ext-head h2{margin:0;font-size:19px;letter-spacing:-.02em} .ext-head p{margin:4px 0 0;color:var(--muted);font-size:12px}
.ext-head-right{display:flex;align-items:center;gap:10px;flex:none} .ext-x{border:0;background:transparent;color:var(--muted);font-size:24px;line-height:1;cursor:pointer;padding:0 4px}
.ext-tabs{display:flex;gap:6px;border-bottom:1px solid var(--line);margin-bottom:12px} .ext-tab{border:0;background:transparent;color:var(--muted);font-weight:700;font-size:13px;padding:9px 12px;cursor:pointer;border-bottom:2px solid transparent;margin-bottom:-1px} .ext-tab.active{color:var(--accent);border-bottom-color:var(--accent)}
.ext-body{overflow:auto;min-height:0} .ext-profile{font-size:11.5px;font-weight:700;color:var(--muted);white-space:nowrap} .ext-profile[data-mode=saved]{color:var(--ok)} .ext-profile[data-mode=offline],.ext-profile[data-mode=off]{color:var(--danger)}
.ext-row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px} .ext-grow{flex:1}
.ext-btn{border:1px solid var(--line-2);border-radius:10px;padding:7px 11px;background:var(--panel-2);color:var(--ink-2);font-weight:600;font-size:12px;cursor:pointer;white-space:nowrap} .ext-btn:hover{border-color:var(--accent);color:var(--accent)} .ext-primary{border:0;background:var(--accent);color:#fff} .ext-primary:hover{color:#fff;filter:brightness(1.08)}
.ext-usage{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums} .ext-crumbs{display:flex;align-items:center;gap:5px;flex-wrap:wrap;margin-bottom:10px;font-size:12.5px} .ext-crumbs button{border:0;background:transparent;color:var(--accent);cursor:pointer;padding:2px 3px;font:inherit} .ext-crumbs span{color:var(--muted)}
.ext-table-wrap{border:1px solid var(--line);border-radius:12px;overflow:auto;max-height:48vh;background:var(--panel-2)} .ext-table{width:100%;border-collapse:collapse;font-size:12.5px} .ext-table th{position:sticky;top:0;background:var(--panel-2);text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.04em} .ext-table td{padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top} .ext-table tr:last-child td{border-bottom:0}
.ext-link{border:0;background:transparent;color:var(--accent);cursor:pointer;padding:0;font:inherit;text-align:left} .ext-link:hover{text-decoration:underline} .ext-ops{white-space:nowrap;text-align:right} .ext-ops .ext-link{margin-left:8px;color:var(--muted);font-size:11.5px} .ext-ops .ext-link:hover{color:var(--accent)}
.ext-size{color:var(--muted);white-space:nowrap;font-variant-numeric:tabular-nums} .ext-sub{font-size:10.5px;color:var(--muted)} .ext-badge{display:inline-block;font-size:10px;padding:2px 6px;border-radius:10px;background:var(--danger);color:#fff;margin-left:4px} .ext-mono{font-family:var(--mono);font-size:11.5px;word-break:break-all} .ext-err{color:var(--danger);font-size:11px;margin-top:2px}
.ext-empty,.ext-note{padding:12px;color:var(--muted);font-size:12.5px} .ext-note.bad{color:var(--danger)} .ext-note[hidden]{display:none}
.ext-form{border:1px solid var(--line);border-radius:12px;padding:12px;margin-bottom:12px;background:var(--panel-2)} .ext-form-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.ext-field{display:flex;flex-direction:column;gap:4px;font-size:11px;color:var(--muted)} .ext-field input,.ext-field textarea,.ext-field select{border:1px solid var(--line-2);border-radius:9px;padding:7px 9px;background:var(--panel);color:var(--ink);font:12.5px var(--mono)} .ext-field textarea{resize:vertical;min-height:38px}
.ext-switch{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--ink-2);padding:7px 0} .ext-actions{display:flex;justify-content:flex-end;gap:8px;margin-top:10px}
.ext-section{border:1px solid var(--line);border-radius:12px;padding:10px 12px;margin-top:12px} .ext-section-head{display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:8px}
.ext-tool{font-size:12px;padding:5px 0;border-bottom:1px solid var(--line)} .ext-tool:last-child{border-bottom:0} .ext-tool details{margin-top:2px} .ext-tool summary{cursor:pointer;color:var(--muted);font-size:11px}
.ext-pre{margin:6px 0 0;padding:8px;border-radius:8px;background:var(--code-bg);border:1px solid var(--code-border);font:11px/1.45 var(--mono);white-space:pre-wrap;word-break:break-word;max-height:34vh;overflow:auto}
.ext-call-form{margin-top:10px;display:flex;flex-direction:column;gap:8px} .ext-file{height:86vh} .ext-file textarea{flex:1;width:100%;margin-top:6px;border:1px solid var(--line-2);border-radius:10px;padding:10px;background:var(--panel-2);color:var(--ink);font:12.5px/1.5 var(--mono);resize:none;min-height:0}
`;
    document.head.appendChild(s);
  }

  /* ------------------------------------------------------------- shell UI */
  function toolButton(id, labelKey, en, sk, svg, onClick) {
    const b = document.createElement('button');
    b.id = id; b.type = 'button'; b.className = 'icon-btn appbar-tool';
    b.setAttribute('aria-pressed', 'false');
    const label = readSettings().lang === 'sk' ? sk : en;
    b.title = label; b.setAttribute('aria-label', label);
    b.dataset.i18nTitle = labelKey; b.dataset.i18nAria = labelKey;
    b.innerHTML = svg;
    b.onclick = onClick;
    return b;
  }
)HTML"
R"HTML(  const FOLDER_SVG = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M3.5 7.5h5.8l1.7 2h9.5v9.1a1.6 1.6 0 0 1-1.6 1.6H5.1a1.6 1.6 0 0 1-1.6-1.6z"/></svg>';
  const MCP_SVG = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<rect x="4" y="4" width="16" height="5" rx="1.6"/><rect x="4" y="10.5" width="16" height="5" rx="1.6"/>' +
    '<rect x="4" y="17" width="16" height="3.5" rx="1.6"/><path d="M7.2 6.5h.01M7.2 13h.01"/></svg>';
  function syncMcpPressed() {
    const b = document.getElementById('mcpBtn'); if (!b) return;
    const m = $('#extModal');
    const tab = document.querySelector('#extModal .ext-tab.active');
    b.setAttribute('aria-pressed', m && m.classList.contains('open') && tab && tab.dataset.tab === 'mcp' ? 'true' : 'false');
  }
  function buildUI() {
    if ($('#toolsBtn') || $('#wsBtn')) return;
    injectCSS();
    const bar = $('.appbar');
    const models = document.getElementById('modelsBtn');
    const wsBtn = toolButton('wsBtn', 'workspace', 'Workspace', 'Pracovný priestor', FOLDER_SVG,
      () => { try { window.dispatchEvent(new CustomEvent('aultrai:ws-toggle')); } catch (e) {} });
    const mcpBtn = toolButton('mcpBtn', 'mcp', 'MCP', 'MCP', MCP_SVG, () => {
      const m = $('#extModal');
      const tab = document.querySelector('#extModal .ext-tab.active');
      if (m && m.classList.contains('open') && tab && tab.dataset.tab === 'mcp') closePanel();
      else openPanel('mcp');
    });
    // Far right of the app bar, after the language switch (owner request):
    // ... language, folder (workspace), MCP -- not next to Models. Move the
    // language switch into the right-hand cluster (before the flex spacer)
    // so the whole group sits at the edge; its buttons keep their handlers.
    const lang = document.getElementById('lang');
    const theme = document.getElementById('theme');
    const spacer = bar ? bar.querySelector('.spacer') : null;
    if (lang && spacer && lang.parentNode === bar) {
      bar.insertBefore(lang, spacer);
      if (theme && theme.parentNode === bar) bar.insertBefore(theme, spacer);
      bar.insertBefore(wsBtn, spacer);
      bar.insertBefore(mcpBtn, spacer);
    } else if (lang && lang.parentNode) {
      lang.parentNode.insertBefore(wsBtn, lang.nextSibling);
      lang.parentNode.insertBefore(mcpBtn, wsBtn.nextSibling);
      if (theme && theme.parentNode) theme.parentNode.insertBefore(theme, lang.nextSibling);
    } else if (models && models.parentNode) {
      models.parentNode.insertBefore(wsBtn, models.nextSibling);
      models.parentNode.insertBefore(mcpBtn, wsBtn.nextSibling);
    } else if (bar) { bar.appendChild(wsBtn); bar.appendChild(mcpBtn); }
    const modal = document.createElement('div'); modal.id = 'extModal'; modal.className = 'ext-modal';
    modal.innerHTML =
      '<div class="ext-sheet" role="dialog" aria-modal="true" aria-label="Workspace and MCP tools">' +
      '<div class="ext-head"><div><h2>Tools</h2><p>Workspace files and MCP servers. The server profile is the source of truth; MCP servers live in mcp.json on the server.</p></div>' +
      '<div class="ext-head-right"><span id="extProfile" class="ext-profile">Profile: …</span><button type="button" class="ext-x" id="extClose" aria-label="Close">×</button></div></div>' +
      '<div class="ext-tabs"><button type="button" class="ext-tab active" data-tab="workspace">Workspace</button><button type="button" class="ext-tab" data-tab="mcp">MCP</button></div>' +
      '<div class="ext-body" id="extBody"></div></div>';
    document.body.appendChild(modal);
    $('#extClose').onclick = closePanel;
    modal.addEventListener('click', (e) => { if (e.target === modal) closePanel(); });
    modal.querySelectorAll('.ext-tab').forEach((b) => { b.onclick = () => setTab(b.dataset.tab); });
    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape') return;
      const file = $('#extFileModal');
      if (file && file.classList.contains('open')) { closeFile(); return; }
      if (modal.classList.contains('open')) closePanel();
    });
  }
  function openPanel(tab) { $('#extModal').classList.add('open'); setTab(tab || 'workspace'); }
  function closePanel() { const m = $('#extModal'); if (m) m.classList.remove('open'); syncMcpPressed(); }
  function setTab(name) {
    document.querySelectorAll('#extModal .ext-tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
    if (name === 'mcp') renderMcp(); else renderWorkspace();
    syncMcpPressed();
  }

  /* ------------------------------------------------------------ workspace */
  function fmtBytes(n) {
    n = Number(n) || 0;
    const u = ['B', 'KB', 'MB', 'GB', 'TB'];
    let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return (i ? n.toFixed(1) : Math.round(n)) + ' ' + u[i];
  }
  function wsJoin(p, name) { return p ? p + '/' + name : name; }
  function baseName(p) { return String(p || '').replace(/[\\/]+$/, '').split(/[\\/]/).pop(); }
  function wsNote(msg, bad) {
    const n = $('#wsNote'); if (!n) return;
    n.hidden = !msg; n.textContent = msg || ''; n.classList.toggle('bad', !!bad);
  }
  function readSettings() {
    try { return JSON.parse(localStorage.getItem('aultrai_web_settings_v1') || '{}') || {}; }
    catch (e) { return {}; }
  }
  function setFilesTool(on) {
    // Same key app.js saves; the event keeps the in-memory settings live.
    const s = readSettings();
    s.tools = Object.assign({}, s.tools || {}, { files: !!on });
    localStorage.setItem('aultrai_web_settings_v1', JSON.stringify(s));
    try { window.dispatchEvent(new CustomEvent('aultrai:settings-changed')); } catch (e) {}
    toast(on ? 'Model file tools on' : 'Model file tools off');
  }
  function renderWorkspace() {
    const b = $('#extBody');
    const st = readSettings();
    const filesOn = !(st.tools && st.tools.files === false);
    b.innerHTML =
      '<label class="ext-switch"><input type="checkbox" id="wsToolFiles"' + (filesOn ? ' checked' : '') + '> Files (workspace) — the model can list, read and write inside chats/&lt;conversation&gt;/ only</label>' +
      '<div class="ext-row"><span class="ext-usage" id="wsUsage">Usage: …</span><span class="ext-grow"></span>' +
      '<button class="ext-btn" id="wsMkdir">New folder</button><button class="ext-btn" id="wsUploadBtn">Upload</button>' +
      '<button class="ext-btn" id="wsZip">Download ZIP</button><button class="ext-btn" id="wsTrash">Trash</button>' +
      '<input type="file" id="wsFile" hidden></div>' +
      '<div class="ext-crumbs" id="wsCrumbs"></div><div class="ext-note" id="wsNote" hidden></div>' +
      '<div class="ext-table-wrap" id="wsTable"></div>';
    $('#wsToolFiles').onchange = (e) => setFilesTool(e.target.checked);
    $('#wsMkdir').onclick = wsMkdir; $('#wsUploadBtn').onclick = () => $('#wsFile').click();
    $('#wsFile').onchange = (e) => wsUpload(e.target.files && e.target.files[0]);
    $('#wsZip').onclick = wsZip;
    $('#wsTrash').onclick = () => { wsTrash = !wsTrash; if (wsTrash) loadTrash(); else wsLoad(wsPath); };
    wsTrash = false; wsLoad(wsPath || '');
  }
  async function wsLoad(path) {
    wsNote('');
    try {
      const j = await getJSON('/api/ws/list?path=' + enc(path || ''));
      wsPath = path || ''; wsRoot = j.root || wsRoot; wsUsage = j.usage || 0; wsTrash = false;
      const u = $('#wsUsage'); if (u) u.textContent = 'Usage: ' + fmtBytes(wsUsage);
      renderCrumbs(); renderEntries(j.entries || []);
    } catch (e) {
      wsNote(unsupported(e) ? 'server build does not support this yet' : e.message, true);
      const t = $('#wsTable'); if (t) t.innerHTML = '';
    }
  }
  function renderCrumbs() {
    const c = $('#wsCrumbs'); if (!c) return;
    const parts = (wsPath || '').split('/').filter(Boolean);
    let html = '<button data-p="">' + esc(baseName(wsRoot) || 'workspace') + '</button>', acc = '';
    parts.forEach((p) => { acc = acc ? acc + '/' + p : p; html += '<span>/</span><button data-p="' + esc(acc) + '">' + esc(p) + '</button>'; });
    c.innerHTML = html;
    c.querySelectorAll('button').forEach((b) => { b.onclick = () => wsLoad(b.dataset.p || ''); });
  }
  function renderEntries(entries) {
    const t = $('#wsTable'); if (!t) return;
    if (!entries.length) { t.innerHTML = '<div class="ext-empty">This folder is empty.</div>'; return; }
    const rows = entries.slice().sort((a, b) => (a.dir !== b.dir) ? (a.dir ? -1 : 1) : String(a.path).localeCompare(String(b.path)));
    t.innerHTML = '<table class="ext-table"><thead><tr><th></th><th>Path</th><th>Size</th><th></th></tr></thead><tbody>' +
      rows.map((e) => {
        const rel = wsPath && String(e.path).startsWith(wsPath + '/') ? e.path.slice(wsPath.length + 1) : e.path;
        return '<tr><td>' + (e.dir ? '📁' : '📄') + '</td><td><button class="ext-link" data-open="' + esc(e.path) + '" data-dir="' + (e.dir ? '1' : '0') + '">' + esc(rel) + '</button></td>' +
          '<td class="ext-size">' + (e.dir ? '—' : fmtBytes(e.size)) + '</td><td class="ext-ops"><button class="ext-link" data-del="' + esc(e.path) + '">Delete</button></td></tr>';
      }).join('') + '</tbody></table>';
    t.querySelectorAll('[data-open]').forEach((b) => { b.onclick = () => (b.dataset.dir === '1' ? wsLoad(b.dataset.open) : openFile(b.dataset.open)); });
    t.querySelectorAll('[data-del]').forEach((b) => { b.onclick = () => wsDelete(b.dataset.del); });
  }
  async function wsMkdir() {
    const name = prompt('New folder name:', 'folder');
    if (!name || !name.trim()) return;
    try {
      const r = await req('/api/ws/mkdir?path=' + enc(wsJoin(wsPath, name.trim())), { method: 'POST' });
      if (!r.ok) throw new Error(await errText(r));
      toast('Folder created'); wsLoad(wsPath);
    } catch (e) { toast(e.message, true); }
  }
  async function wsDelete(path) {
    if (!confirm('Delete "' + path + '"? It moves to Trash.')) return;
    try {
      const r = await req('/api/ws/entry?path=' + enc(path), { method: 'DELETE' });
      if (!r.ok) throw new Error(await errText(r));
      toast('Moved to Trash'); wsLoad(wsPath);
    } catch (e) { toast(e.message, true); }
  }
  async function wsUpload(file) {
    if (!file) return;
    try {
      const text = TEXT_EXT.test(file.name), body = text ? await file.text() : await file.arrayBuffer();
      const r = await req('/api/ws/file?path=' + enc(wsJoin(wsPath, file.name)), { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: body });
      if (!r.ok) throw new Error(await errText(r));
      toast('Uploaded ' + file.name); wsLoad(wsPath);
    } catch (e) { toast(e.message, true); }
    const inp = $('#wsFile'); if (inp) inp.value = '';
  }
  function wsZip() {
    const a = document.createElement('a');
    a.href = apiRoot() + '/api/ws/zip?path=' + enc(wsPath || ''); a.download = 'workspace.zip'; a.rel = 'noopener'; a.style.display = 'none';
    document.body.appendChild(a); a.click(); a.remove();
  }
  async function loadTrash() {
    wsTrash = true; wsNote('');
    const u = $('#wsUsage'); if (u) u.textContent = 'Trash';
    const c = $('#wsCrumbs');
    if (c) { c.innerHTML = '<button type="button">← Files</button>'; c.querySelector('button').onclick = () => { wsTrash = false; wsLoad(wsPath); }; }
    const t = $('#wsTable');
    try {
      const j = await getJSON('/api/ws/trash'), parts = j.entries || [];
      if (!parts.length) { t.innerHTML = '<div class="ext-empty">Trash is empty.</div>'; return; }
      t.innerHTML = '<table class="ext-table"><thead><tr><th>Name</th><th>Type</th><th></th></tr></thead><tbody>' +
        parts.map((e) => '<tr><td>' + (e.dir ? '📁 ' : '📄 ') + esc(e.path) + '</td><td class="ext-size">' + (e.dir ? 'folder' : 'file') + '</td>' +
)HTML"
R"HTML(          '<td class="ext-ops"><button class="ext-link" data-restore="' + esc(e.path) + '">Restore</button></td></tr>').join('') + '</tbody></table>';
      t.querySelectorAll('[data-restore]').forEach((b) => { b.onclick = () => restore(b.dataset.restore); });
    } catch (e) { t.innerHTML = ''; wsNote(unsupported(e) ? 'server build does not support this yet' : e.message, true); }
  }
  async function restore(name) {
    try {
      const r = await req('/api/ws/restore?name=' + enc(name), { method: 'POST' });
      if (!r.ok) throw new Error(await errText(r));
      toast('Restored ' + name); loadTrash();
    } catch (e) { toast(e.message, true); }
  }
  function closeFile() { const m = $('#extFileModal'); if (!m) return; m.classList.remove('open'); m.innerHTML = ''; }
  async function openFile(path) {
    try {
      const r = await req('/api/ws/file?path=' + enc(path), { cache: 'no-store' });
      if (!r.ok) throw new Error(await errText(r));
      if (r.headers.get('X-Aultrai-Binary') === '1') { toast('Binary file — open it locally or download the ZIP.', true); return; }
      showEditor(path, await r.text());
    } catch (e) { wsNote(unsupported(e) ? 'server build does not support this yet' : e.message, true); }
  }
  function showEditor(path, text) {
    let m = $('#extFileModal');
    if (!m) {
      m = document.createElement('div'); m.id = 'extFileModal'; m.className = 'ext-modal ext-on-top';
      document.body.appendChild(m); m.addEventListener('click', (e) => { if (e.target === m) closeFile(); });
    }
    m.innerHTML = '<div class="ext-sheet ext-file"><div class="ext-head"><div><h2>' + esc(path) + '</h2><p>' +
      fmtBytes(text.length) + ' · saved to the workspace</p></div><button type="button" class="ext-x" id="extFileX" aria-label="Close">×</button></div>' +
      '<textarea id="extFileText" spellcheck="false"></textarea>' +
      '<div class="ext-actions"><button class="ext-btn" id="extFileClose">Close</button><button class="ext-btn ext-primary" id="extFileSave">Save</button></div></div>';
    m.classList.add('open');
    const ta = $('#extFileText'); ta.value = text;
    $('#extFileX').onclick = closeFile; $('#extFileClose').onclick = closeFile;
    $('#extFileSave').onclick = async () => {
      try {
        const r = await req('/api/ws/file?path=' + enc(path), { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: ta.value });
        if (!r.ok) throw new Error(await errText(r));
        toast('Saved ' + path); closeFile();
      } catch (e) { toast(e.message, true); }
    };
    ta.focus();
  }

  /* ----------------------------------------------------------------- MCP */
  function mcpNote(msg, bad, pre) {
    const n = $('#mcpNote'); if (!n) return;
    n.hidden = !msg; n.textContent = msg || ''; n.classList.toggle('bad', !!bad); n.classList.toggle('ext-pre', !!pre);
  }
  function formNote(msg, bad) {
    const n = $('#mcpFormNote'); if (!n) return;
    n.hidden = !msg; n.textContent = msg || ''; n.classList.toggle('bad', !!bad);
  }
  function renderMcp() {
    const b = $('#extBody');
    b.innerHTML =
      '<div class="ext-bad" id="mcpWarningBanner">' +
      'MCP servers run outside the workspace sandbox with your user permissions. A server can read and write any file you can, use the network, and run commands.' +
      '</div>' +
      '<div class="ext-row"><button class="ext-btn ext-primary" id="mcpAdd">Add server</button>' +
      '<button class="ext-btn" id="mcpDiscover">Discover tools</button><span class="ext-grow"></span></div>' +
      '<div id="mcpCatalog"></div>' +
      '<div id="mcpForm"></div><div class="ext-table-wrap" id="mcpTable"></div>' +
      '<div class="ext-section" id="mcpToolsBox"><div class="ext-note">Press "Discover tools" to list tools.</div></div>' +
      '<div class="ext-note" id="mcpNote" hidden></div>';
    $('#mcpAdd').onclick = () => mcpForm(null); $('#mcpDiscover').onclick = discover; mcpNote(''); loadMcp();
  }
  async function loadMcp() {
    const table = $('#mcpTable'); if (!table) return;
    const cat = $('#mcpCatalog'); if (cat) cat.innerHTML = '';
    let cfg = [], live = {};
    try {
      const j = await getJSON('/api/mcp/servers');
      cfg = Array.isArray(j.servers) ? j.servers : [];
      cfg.forEach((s) => { live[s.id] = s; });
    } catch (e) {
      mcpNote(mcpError(e), true);
      if (!cfg.length) { table.innerHTML = '<div class="ext-empty">MCP is not available.</div>'; return; }
    }
    // Load catalog (always attempt, even when cfg is empty — that's the point of discovery)
    let catalog = [];
    try {
      const j = await getJSON('/api/mcp/catalog');
      catalog = Array.isArray(j) ? j : [];
    } catch (e) {
      // catalog optional; continue without it, show note below
      catalog = [];
    }
    // Render catalog cards (always render, even if cfg empty)
    if (catalog && catalog.length) {
      const cardHtml = catalog.map((s) => {
        const isNew = !cfg.some((c) => c.id === s.id);
        const badge = isNew ? ' <span class="ext-badge">full</span>' : '';
        return '<div class="ext-tool"><div>' + (isNew ? '<b>[new]</b> ' : '') + '</div>' +
          '<span>' + esc(s.name || s.id) + '</span>' +
          '<div class="ext-sub">' + esc(s.command || '') + '</div>' +
          '<div>' + esc(s.args?.join(' ') || '') + '</div>' +
          badge +
          '<button class="ext-btn ext-small ext-primary" data-id="' + esc(s.id) + '">Add</button>' +
          '</div>';
      }).join(' ');
      cat.innerHTML = '<div class="ext-section-head"><b>MCP Catalog</b> <span class="ext-sub" id="mcpCatalogLabel">runs outside the sandbox</span></div>' + cardHtml;
      // Add click handlers for Add buttons
      cat.querySelectorAll('[data-id]').forEach((b) => {
        b.onclick = () => {
          const id = b.dataset.id;
          if (!confirm('Add MCP server "' + id + '" from catalog?')) return;
          const entry = catalog.find((c) => c.id === id);
          if (entry) mcpForm(entry);
        };
      });
    } else if (!cfg.length) {
      // No servers configured AND no catalog entries: modest note, not a silent empty section
      cat.innerHTML = '<div class="ext-note">Add servers from the catalog to enable MCP tools.</div>';
    } else {
      // Servers configured but no catalog entries matching: note
      cat.innerHTML = '<div class="ext-note">Catalog has no entries matching your current servers.</div>';
    }
    // Render server table
    table.innerHTML = '<table class="ext-table"><thead><tr><th>Name</th><th>Command</th><th>Enabled</th><th>Status</th><th>Tools</th><th></th></tr></thead><tbody>' +
      cfg.map((s) => {
        const l = (live && live[s.id]) || {}, args = Array.isArray(s.args) ? s.args.join(' ') : '';
        return '<tr><td>' + esc(s.name || s.id) + '<div class="ext-sub">' + esc(s.id) + '</div></td><td class="ext-mono">' + esc(s.command || '') + (args ? ' ' + esc(args) : '') + '</td>' +
          '<td>' + (s.enabled ? 'yes' : 'no') + '</td><td>' + esc(l.status || '—') + (l.error ? '<div class="ext-err">' + esc(l.error) + '</div>' : '') + '</td>' +
          '<td>' + (l.tools != null ? l.tools : '—') + '</td><td class="ext-ops"><button class="ext-link" data-test="' + esc(s.id) + '">Test</button>' +
          '<button class="ext-link" data-edit="' + esc(s.id) + '">Edit</button><button class="ext-link" data-del="' + esc(s.id) + '">Delete</button></td></tr>';
      }).join('') + '</tbody></table>';
    table.querySelectorAll('[data-test]').forEach((b) => { b.onclick = () => testServer(b.dataset.test); });
    table.querySelectorAll('[data-edit]').forEach((b) => { b.onclick = () => mcpForm(cfg.find((x) => x && x.id === b.dataset.edit)); });
    table.querySelectorAll('[data-del]').forEach((b) => { b.onclick = () => deleteServer(b.dataset.del); });
  }
  function mcpForm(s) {
    editingId = s ? s.id : null;
    const f = $('#mcpForm'); if (!f) return;
    const args = s && Array.isArray(s.args) ? JSON.stringify(s.args) : '[]';
    const env = s && s.env && typeof s.env === 'object' ? JSON.stringify(s.env) : '{}';
    f.innerHTML = '<div class="ext-form"><div class="ext-form-grid">' +
      '<label class="ext-field"><span>id</span><input id="mcpId" spellcheck="false" value="' + esc(s ? s.id : '') + '"></label>' +
      '<label class="ext-field"><span>name</span><input id="mcpName" spellcheck="false" value="' + esc(s ? (s.name || '') : '') + '"></label>' +
      '<label class="ext-field"><span>command</span><input id="mcpCommand" spellcheck="false" value="' + esc(s ? (s.command || '') : '') + '"></label>' +
      '<label class="ext-field"><span>enabled</span><span class="ext-switch"><input type="checkbox" id="mcpEnabled"' + (s && s.enabled ? ' checked' : '') + '> enabled</span></label>' +
      '<label class="ext-field"><span>args (JSON array)</span><input id="mcpArgs" spellcheck="false" value="' + esc(args) + '"></label>' +
      '<label class="ext-field"><span>env ({"NAME":{"from_env":"ENV_VAR"}})</span><input id="mcpEnv" spellcheck="false" value="' + esc(env) + '"></label>' +
      '</div><div class="ext-note">Env values are references only: {"NAME":{"from_env":"ENV_VAR"}}. Literal values are rejected by the server.</div>' +
      '<div class="ext-actions"><button class="ext-btn" id="mcpCancel">Cancel</button>' +
      '<button class="ext-btn ext-primary" id="mcpSave">Save</button></div><div class="ext-note" id="mcpFormNote" hidden></div></div>';
    f.scrollIntoView({ block: 'nearest' });
    $('#mcpCancel').onclick = () => { f.innerHTML = ''; editingId = null; }; $('#mcpSave').onclick = saveServer;
  }
  function envRefError(env) {
    for (const k of Object.keys(env)) {
      const v = env[k];
      if (!v || typeof v !== 'object' || Array.isArray(v) || Object.keys(v).length !== 1 ||
          typeof v.from_env !== 'string' || !v.from_env)
        return k;
    }
    return null;
  }
  async function saveServer() {
    const id = ($('#mcpId').value || '').trim(), name = ($('#mcpName').value || '').trim() || id, command = ($('#mcpCommand').value || '').trim();
    if (!id || !command) { formNote('id and command are required', true); return; }
    let args, env;
    try { args = JSON.parse($('#mcpArgs').value || '[]'); if (!Array.isArray(args)) throw new Error('must be a JSON array'); }
    catch (e) { formNote('args: ' + e.message, true); return; }
    try { env = JSON.parse($('#mcpEnv').value || '{}'); if (!env || typeof env !== 'object' || Array.isArray(env)) throw new Error('must be a JSON object'); }
    catch (e) { formNote('env: ' + e.message, true); return; }
    const bad = envRefError(env);
    if (bad) { formNote('env.' + bad + ' must be {"from_env":"ENV_VAR"}; literal values are not allowed', true); return; }
    const entry = { id: id, name: name, command: command, args: args, env: env, enabled: $('#mcpEnabled').checked };
    const old = editingId;
    try {
      if (old && old !== id) {
        const r = await req('/api/mcp/servers?id=' + enc(old), { method: 'DELETE' });
        if (!r.ok && r.status !== 404) { const e = new Error(await errText(r)); e.status = r.status; throw e; }
      }
      const r = await req('/api/mcp/servers?id=' + enc(id), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(entry) });
      if (!r.ok) { const e = new Error(await errText(r)); e.status = r.status; throw e; }
      toast('MCP server saved'); const f = $('#mcpForm'); if (f) f.innerHTML = ''; editingId = null; loadMcp();
    } catch (e) { formNote(mcpError(e), true); }
  }
  async function deleteServer(id) {
    if (!confirm('Delete MCP server "' + id + '"?')) return;
    try {
      const r = await req('/api/mcp/servers?id=' + enc(id), { method: 'DELETE' });
      if (!r.ok) { const e = new Error(await errText(r)); e.status = r.status; throw e; }
      toast('MCP server deleted');
      if (editingId === id) { const f = $('#mcpForm'); if (f) f.innerHTML = ''; editingId = null; }
      loadMcp();
)HTML"
R"HTML(    } catch (e) { mcpNote(mcpError(e), true); }
  }
  async function testServer(id) {
    mcpNote('Testing ' + id + '…', false, true);
    try {
      const j = await getJSON('/api/mcp/test?id=' + enc(id), { method: 'POST' });
      mcpNote(JSON.stringify(j, null, 2), false, true);
      const n = (j.tools || []).length;
      toast('MCP test ok · ' + n + ' tool' + (n === 1 ? '' : 's')); loadMcp();
    } catch (e) { mcpNote(mcpError(e), true, true); }
  }
  async function discover() {
    const box = $('#mcpToolsBox'); if (!box) return;
    box.innerHTML = '<div class="ext-note">Discovering…</div>';
    try {
      const j = await getJSON('/api/mcp/tools');
      mcpTools = Array.isArray(j.tools) ? j.tools : [];
      const list = mcpTools.length ? mcpTools.map((t) => {
        let schema = 'null';
        try { schema = JSON.stringify(t.schema || null, null, 2); } catch (e) {}
        return '<div class="ext-tool"><b>' + esc(t.server) + '</b> · ' + esc(t.name) + '<details><summary>schema</summary><pre class="ext-pre">' + esc(schema) + '</pre></details></div>';
      }).join('') : '<div class="ext-empty">No tools discovered. Enable a server and test it first.</div>';
      const opts = mcpTools.map((t, i) => '<option value="' + i + '">' + esc(t.server) + ' · ' + esc(t.name) + '</option>').join('');
      box.innerHTML = '<div class="ext-section-head"><b>Discovered tools</b><span>' + mcpTools.length + '</span></div>' + list +
        '<div class="ext-call-form"><label class="ext-field"><span>Tool</span><select id="mcpToolSel">' + opts + '</select></label>' +
        '<label class="ext-field"><span>Arguments (JSON object)</span><textarea id="mcpCallArgs" rows="3" spellcheck="false">{}</textarea></label>' +
        '<button class="ext-btn ext-primary" id="mcpCallBtn"' + (mcpTools.length ? '' : ' disabled') + '>Call</button><pre class="ext-pre" id="mcpCallOut" hidden></pre></div>';
      $('#mcpCallBtn').onclick = callTool;
    } catch (e) {
      box.innerHTML = '<div class="ext-note' + (unsupported(e) ? '' : ' bad') + '">' + esc(mcpError(e)) + '</div>';
    }
  }
  async function callTool() {
    const sel = $('#mcpToolSel'), out = $('#mcpCallOut');
    if (!sel || !out) return;
    const t = mcpTools[Number(sel.value)]; if (!t) return;
    let args;
    try { args = JSON.parse($('#mcpCallArgs').value || '{}'); if (!args || typeof args !== 'object' || Array.isArray(args)) throw new Error('must be a JSON object'); }
    catch (e) { out.hidden = false; out.textContent = 'Arguments: ' + e.message; return; }
    out.hidden = false; out.textContent = 'Calling ' + t.server + ' · ' + t.name + '…';
    try {
      const j = await getJSON('/api/mcp/call', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ server: t.server, tool: t.name, arguments: args }) });
      out.textContent = JSON.stringify(j, null, 2);
    } catch (e) { out.textContent = mcpError(e); }
  }

  function init() {
    buildUI(); initProfile();
    // A model ws_write/ws_mkdir refreshes the open workspace listing.
    window.addEventListener('aultrai:ws-changed', () => {
      const m = $('#extModal');
      if (!m || !m.classList.contains('open') || wsTrash || !$('#wsToolFiles')) return;
      wsLoad(wsPath);
    });
    // Both app bar entry points need the local server; disable them while it
    // is unreachable (the status dot already shows the same state).
    window.addEventListener('aultrai:server-state', (e) => {
      const on = !!(e.detail && e.detail.online);
      const w = $('#wsBtn'), m = $('#mcpBtn');
      if (w) w.disabled = !on;
      if (m) m.disabled = !on;
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();

</script>
<script>
/* Right-hand workspace pane: file tree, tabs and a sandboxed preview.
 *
 * One responsibility: browsing chats/<conversation>/ and previewing files.
 * Paths are resolved with AulWs (web/ws_sandbox.js); the server validates with
 * ws_abs() and serves HTML under a CSP sandbox. The iframe here never gets
 * allow-same-origin, so a generated page cannot touch the UI or /api/*.
 */
(() => {
  'use strict';
  const $ = (s, r) => (r || document).querySelector(s);
  const esc = (window.AulRender && window.AulRender.esc) ||
    ((s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])));
  const enc = encodeURIComponent;
  const LS = 'aultrai_ws_ui_v1';
  const MINW = 280, MAXW = 620, CHAT_MIN = 480;

  const TEXT = {
    en: {
      workspace: 'Workspace', newFile: '+ File', newFolder: '+ Folder', upload: 'Upload',
      zip: 'ZIP', trash: 'Trash', refresh: 'Refresh', filter: 'Filter files',
      selectFile: 'Select a file', emptyFolder: 'This folder is empty', noMatch: 'No matching files',
      offline: 'Cannot reach the server', run: 'Run', reload: 'Reload', openTab: 'Open in new tab',
      inspect3d: '🔬 3D X-Ray', close: 'Close tab', binary: 'Binary file', truncated: 'truncated at 64 KB',
      restore: 'Restore', back: 'Back to files', noConv: 'No conversation',
      newFileName: 'New file name:', newFolderName: 'New folder name:', trashEmpty: 'Trash is empty.'
    },
    sk: {
      workspace: 'Pracovný priestor', newFile: '+ Súbor', newFolder: '+ Zložka', upload: 'Nahrať',
      zip: 'ZIP', trash: 'Kôš', refresh: 'Obnoviť', filter: 'Filtrovať súbory',
      selectFile: 'Vyber súbor', emptyFolder: 'Táto zložka je prázdna', noMatch: 'Žiadne zodpovedajúce súbory',
      offline: 'Server nie je dostupný', run: 'Spustiť', reload: 'Obnoviť', openTab: 'Otvoriť v novej karte',
      inspect3d: '🔬 3D X-Ray', close: 'Zavrieť kartu', binary: 'Binárny súbor', truncated: 'skrátené na 64 KB',
      restore: 'Obnoviť', back: 'Späť na súbory', noConv: 'Žiadna konverzácia',
      newFileName: 'Názov nového súboru:', newFolderName: 'Názov novej zložky:', trashEmpty: 'Kôš je prázdny.'
    }
  };

  let lang = 'en', convId = '', state = null, entries = [], filter = '', trash = false;
  let online = true, dragging = false, dragX = 0, dragW = 0, pvSeq = 0;
  let pane = null, splitter = null;

  const settings = () => { try { return JSON.parse(localStorage.getItem('aultrai_web_settings_v1') || '{}') || {}; } catch { return {}; } };
  const t = (k) => (TEXT[lang] || TEXT.en)[k] || k;
  const apiRoot = () => String(settings().api || location.origin).replace(/\/+$/, '');
  const root = () => 'chats/' + convId;
  const joinRoot = (rel) => root() + '/' + rel;
  const relOf = (full) => full.startsWith(root() + '/') ? full.slice(root().length + 1) : '';
  const isOverlay = () => window.matchMedia('(max-width:1100px)').matches;

  function toast(msg, bad) {
    const el = $('#toast'); if (!el) return;
    el.textContent = msg; el.classList.toggle('bad', !!bad); el.classList.add('show');
    clearTimeout(toast._t); toast._t = setTimeout(() => el.classList.remove('show'), 2800);
  }
  async function errText(r) {
    try {
      const s = await r.text();
      try { const j = JSON.parse(s); if (j && j.error) return j.error; } catch {}
      return s || ('HTTP ' + r.status);
    } catch { return 'HTTP ' + r.status; }
  }
  function req(path, opts) {
    return fetch(apiRoot() + path, Object.assign({ cache: 'no-store' }, opts || {}));
  }
  function notifyChanged(full) {
    try { window.dispatchEvent(new CustomEvent('aultrai:ws-changed', { detail: { path: full } })); } catch {}
  }
  function fmtBytes(n) {
    n = Number(n) || 0;
    const u = ['B', 'KB', 'MB', 'GB'];
    let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return (i ? n.toFixed(1) : Math.round(n)) + ' ' + u[i];
  }

  /* --------------------------------------------------------------- state */
  function loadStates() {
    try { const j = JSON.parse(localStorage.getItem(LS) || '{}'); return j && typeof j === 'object' ? j : {}; }
    catch { return {}; }
  }
  function stateFor(id, create) {
    const all = loadStates();
    let s = all[id];
    if ((!s || typeof s !== 'object') && create) {
      // New conversations start with the workspace pane OPEN; a stored state
      // (user closed it there) is never overwritten by this default.
      s = { open: true, width: 340, tabs: [], active: '', expanded: [], folder: '' };
      all[id] = s;
      try { localStorage.setItem(LS, JSON.stringify(all)); } catch {}
    }
    if (!s) return null;
    if (typeof s.open !== 'boolean') s.open = true;
    s.tabs = Array.isArray(s.tabs) ? s.tabs : [];
    s.expanded = Array.isArray(s.expanded) ? s.expanded : [];
    s.width = Number(s.width) || 340;
    s.active = typeof s.active === 'string' ? s.active : '';
    s.folder = typeof s.folder === 'string' ? s.folder : '';
    return s;
  }
  function saveState() {
    if (!convId || !state) return;
    const all = loadStates(); all[convId] = state;
    try { localStorage.setItem(LS, JSON.stringify(all)); } catch {}
  }
  function pressed(on) {
    const b = document.getElementById('wsBtn');
    if (b) b.setAttribute('aria-pressed', on ? 'true' : 'false');
  }

  /* ----------------------------------------------------------------- UI */
  function build() {
    if ($('#wsPane')) return;
    const app = $('.app'); if (!app) return;
    splitter = document.createElement('div');
    splitter.id = 'wsSplitter'; splitter.className = 'ws-splitter'; splitter.hidden = true;
    pane = document.createElement('aside');
    pane.id = 'wsPane'; pane.className = 'ws-pane'; pane.hidden = true;
    pane.setAttribute('aria-label', t('workspace'));
    pane.innerHTML =
      '<div class="ws-head"><div class="ws-head-main"><span class="ws-title" data-ws-label="workspace">Workspace</span>' +
      '<span class="ws-folder" id="wsFolder"></span></div>' +
      '<div class="ws-head-actions">' +
      '<button type="button" class="ws-btn" id="wsRefresh" data-ws-title="refresh">↻</button>' +
      '</div></div>' +
      '<div class="ws-actions">' +
      '<button type="button" class="ws-btn" id="wsNewFile" data-ws-label="newFile">+ File</button>' +
      '<button type="button" class="ws-btn" id="wsNewFolder" data-ws-label="newFolder">+ Folder</button>' +
      '<button type="button" class="ws-btn" id="wsUploadBtn" data-ws-label="upload">Upload</button>' +
      '<button type="button" class="ws-btn" id="wsZip" data-ws-label="zip">ZIP</button>' +
      '<button type="button" class="ws-btn" id="wsTrash" data-ws-label="trash">Trash</button>' +
      '<input type="file" id="wsUpload" hidden></div>' +
      '<div class="ws-tabs" id="wsTabs"></div>' +
      '<div class="ws-filter"><svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="4.2" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M10.4 10.4L14 14" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>' +
      '<input id="wsFilter" type="search" autocomplete="off" spellcheck="false"></div>' +
      '<div class="ws-tree" id="wsTree"></div>' +
      '<div class="ws-preview" id="wsPreview"></div>';
    app.appendChild(splitter);
    app.appendChild(pane);

    $('#wsRefresh').onclick = () => { trash = false; refresh(); };
    $('#wsNewFile').onclick = newFile;
    $('#wsNewFolder').onclick = newFolder;
    $('#wsUploadBtn').onclick = () => $('#wsUpload').click();
    $('#wsUpload').onchange = (e) => upload(e.target.files && e.target.files[0]);
    $('#wsZip').onclick = () => {
      if (!convId) return;
      const a = document.createElement('a');
      a.href = apiRoot() + '/api/ws/zip?path=' + enc(root()); a.download = 'workspace.zip';
      a.rel = 'noopener'; a.style.display = 'none';
      document.body.appendChild(a); a.click(); a.remove();
    };
    $('#wsTrash').onclick = () => {
      if (trash) { trash = false; refresh(); }
      else { trash = true; loadTrash(); }
    };
    $('#wsFilter').oninput = (e) => { filter = e.target.value || ''; renderTree(); };
)HTML"
R"HTML(    $('#wsTabs').onclick = (e) => {
      const tab = e.target.closest('[data-tab]');
      const add = e.target.closest('#wsTabAdd');
      if (add) return newFile();
      if (!tab) return;
      if (e.target.closest('[data-close]')) return closeTab(tab.dataset.tab);
      openTab(tab.dataset.tab);
    };
    splitter.addEventListener('pointerdown', (e) => {
      if (!state || !state.open || isOverlay()) return;
      dragging = true; dragX = e.clientX; dragW = pane.getBoundingClientRect().width;
      splitter.classList.add('drag'); splitter.setPointerCapture(e.pointerId);
      document.body.classList.add('ws-resizing');
    });
    splitter.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      const w = Math.max(MINW, Math.min(MAXW, dragW + dragX - e.clientX));
      state.width = w; applyWidth();
    });
    const endDrag = () => {
      if (!dragging) return;
      dragging = false; splitter.classList.remove('drag');
      document.body.classList.remove('ws-resizing'); saveState();
    };
    splitter.addEventListener('pointerup', endDrag);
    splitter.addEventListener('pointercancel', endDrag);
    applyLabels();
  }

  function applyLabels() {
    document.querySelectorAll('[data-ws-label]').forEach((el) => { el.textContent = t(el.dataset.wsLabel); });
    document.querySelectorAll('[data-ws-title]').forEach((el) => { el.title = t(el.dataset.wsTitle); });
    const f = $('#wsFilter');
    if (f) { f.placeholder = t('filter'); f.setAttribute('aria-label', t('filter')); }
  }

  function applyWidth() {
    if (!pane || !state) return;
    if (isOverlay()) { pane.style.flex = ''; splitter.hidden = true; return; }
    const sideW = ($('.side') && $('.side').getBoundingClientRect().width) || 260;
    const avail = window.innerWidth - sideW - CHAT_MIN - 70;
    if (avail < MINW) { setOpen(false); return; }
    state.width = Math.max(MINW, Math.min(MAXW, Math.min(state.width || 340, avail)));
    pane.style.flex = '0 0 ' + state.width + 'px';
    splitter.hidden = !state.open || isOverlay();
  }

  function setOpen(on) {
    if (!convId || !state) return;
    state.open = !!on; saveState();
    pane.hidden = !on;
    splitter.hidden = !on || isOverlay();
    pressed(on);
    if (on) { applyWidth(); refresh(); renderTabs(); renderPreview(); }
  }

  function onConv(id) {
    if (id === convId) return;
    saveState();
    convId = id || '';
    state = convId ? stateFor(convId, true) : null;
    trash = false; entries = []; filter = '';
    const f = $('#wsFilter'); if (f) f.value = '';
    if (!convId || !state) { if (pane) pane.hidden = true; if (splitter) splitter.hidden = true; pressed(false); return; }
    $('#wsFolder').textContent = root() + '/';
    if (state.open) setOpen(true); else { pane.hidden = true; splitter.hidden = true; pressed(false); }
  }

  /* ---------------------------------------------------------------- tree */
  function refresh() {
    if (!convId) return Promise.resolve();
    trash = false;
    return req('/api/ws/list?path=' + enc(root()))
      .then(async (r) => {
        if (!r.ok) {
          const msg = await errText(r);
          if (/not a directory/.test(msg)) { entries = []; online = true; renderTree(); return; }
          throw new Error(msg);
        }
        const j = await r.json();
        entries = Array.isArray(j.entries) ? j.entries : [];
        online = true;
        renderTree();
      })
      .catch((e) => {
        if (e && e.name === 'TypeError') { online = false; renderError(''); }
        else {
          const box = $('#wsTree');
          if (box) box.innerHTML = '<div class="ws-error">' + esc(e.message || String(e)) + '</div>';
        }
      });
  }

  function buildTree() {
    const top = { name: '', rel: '', dir: true, children: new Map() };
    for (const e of entries) {
      let rel = String(e.path || '');
      const base = root();
      if (rel === base) continue;
      if (!rel.startsWith(base + '/')) continue;
      rel = rel.slice(base.length + 1);
      const segs = rel.split('/').filter(Boolean);
      let node = top, acc = '';
      for (let i = 0; i < segs.length; i++) {
        acc = acc ? acc + '/' + segs[i] : segs[i];
        const last = i === segs.length - 1;
        let child = node.children.get(segs[i]);
        if (!child) {
          child = { name: segs[i], rel: acc, dir: last ? !!e.dir : true, children: new Map(), size: e.size || 0 };
          node.children.set(segs[i], child);
        }
        node = child;
      }
    }
    return top;
  }
  function glyph(name) {
    const k = AulWs.kind(name);
    return k === 'html' ? '<>' : k === 'text' ? '#' : k === 'image' ? '◫' : '·';
  }
  function hasMatch(node, q) {
    if (node.rel.toLowerCase().includes(q)) return true;
    for (const c of node.children.values()) if (hasMatch(c, q)) return true;
    return false;
  }
  function renderTree() {
    const box = $('#wsTree'); if (!box) return;
    if (trash) return;
    if (!convId) { box.innerHTML = '<div class="ws-empty">' + esc(t('noConv')) + '</div>'; return; }
    if (!online) { box.innerHTML = '<div class="ws-error">' + esc(t('offline')) + '</div>'; return; }
    const q = filter.trim().toLowerCase();
    const top = buildTree();
    const out = [];
    const walk = (node, depth) => {
      const kids = [...node.children.values()].sort((a, b) => a.dir !== b.dir ? (a.dir ? -1 : 1) : a.name.localeCompare(b.name));
      for (const k of kids) {
        if (q && !hasMatch(k, q)) continue;
        const open = k.dir && (state.expanded.includes(k.rel) || !!q);
        out.push('<div class="ws-row' + (k.dir ? ' dir' : ' file') + '" data-rel="' + esc(k.rel) + '" data-dir="' + (k.dir ? '1' : '0') + '"' +
          ' style="padding-left:' + (7 + depth * 13) + 'px">' +
          '<span class="ws-chev">' + (k.dir ? (open ? '▾' : '▸') : '') + '</span>' +
          '<span class="ws-glyph">' + (k.dir ? '▭' : glyph(k.name)) + '</span>' +
          '<span class="ws-name">' + esc(k.name) + '</span>' +
          (k.dir ? '' : '<span class="ws-size">' + fmtBytes(k.size) + '</span>') + '</div>');
        if (open) walk(k, depth + 1);
      }
    };
    walk(top, 0);
    box.innerHTML = out.length ? out.join('') :
      '<div class="ws-empty">' + esc(t(q ? 'noMatch' : 'emptyFolder')) + '</div>';
    box.querySelectorAll('.ws-row').forEach((row) => {
      row.onclick = () => {
        const rel = row.dataset.rel;
        if (row.dataset.dir === '1') {
          const i = state.expanded.indexOf(rel);
          if (i >= 0) state.expanded.splice(i, 1); else state.expanded.push(rel);
          state.folder = rel; saveState(); renderTree();
        } else openTab(rel);
      };
    });
  }

  function renderError(msg) {
    const box = $('#wsTree'); if (box) box.innerHTML = '<div class="ws-error">' + esc(t('offline')) + '</div>';
    const pv = $('#wsPreview'); if (pv) pv.innerHTML = '<div class="ws-error">' + esc(t('offline')) + (msg ? '<div class="ws-sub">' + esc(msg) + '</div>' : '') + '</div>';
  }

  /* ---------------------------------------------------------------- tabs */
  function renderTabs() {
    const box = $('#wsTabs'); if (!box || !state) return;
    box.innerHTML = state.tabs.map((rel) => {
      const name = rel.split('/').pop();
      return '<div class="ws-tab' + (rel === state.active ? ' active' : '') + '" data-tab="' + esc(rel) + '" title="' + esc(rel) + '">' +
        '<span class="ws-tab-name">' + esc(name) + '</span>' +
        '<button type="button" class="ws-tab-x" data-close="1" aria-label="' + esc(t('close')) + '">×</button></div>';
    }).join('') + '<button type="button" class="ws-tab-add" id="wsTabAdd" title="' + esc(t('newFile')) + '" aria-label="' + esc(t('newFile')) + '">+</button>';
  }
  function openTab(rel) {
    if (!state || !rel) return;
    if (!state.tabs.includes(rel)) state.tabs.push(rel);
    state.active = rel; saveState();
    renderTabs(); renderPreview();
  }
  function closeTab(rel) {
    if (!state) return;
    const i = state.tabs.indexOf(rel);
    if (i < 0) return;
    state.tabs.splice(i, 1);
    if (state.active === rel) state.active = state.tabs[Math.max(0, i - 1)] || state.tabs[0] || '';
    saveState(); renderTabs(); renderPreview();
  }

  /* ------------------------------------------------------------- preview */
  function wsUrl(rel) { return apiRoot() + '/ws/' + joinRoot(rel).split('/').map(enc).join('/'); }
  async function renderPreview() {
    const box = $('#wsPreview'); if (!box) return;
    const seq = ++pvSeq;
    const rel = state && state.active;
    if (!rel) { box.innerHTML = '<div class="ws-empty">' + esc(t('selectFile')) + '</div>'; return; }
    if (!online) { box.innerHTML = '<div class="ws-error">' + esc(t('offline')) + '</div>'; return; }
    const kind = AulWs.kind(rel);
    const name = esc(rel.split('/').pop());
    if (kind === 'html') {
      const inspectorUrl = apiRoot().replace(/\/+$/, '') + '/aultrai_3d_silicon_hardware_x_ray_inspector.html?target=' + encodeURIComponent(wsUrl(rel));
      box.innerHTML = '<div class="ws-pv-bar"><button type="button" class="ws-btn" id="wsRun">' + esc(t('run')) + '</button>' +
        '<a class="ws-btn" id="wsOpen" target="_blank" rel="noopener" href="' + esc(wsUrl(rel)) + '">' + esc(t('openTab')) + '</a>' +
        '<button type="button" class="ws-btn" id="wsInspect3D" title="' + esc(t('inspect3d')) + '">' + esc(t('inspect3d')) + '</button>' +
        '<span class="ws-pv-name">' + name + '</span></div>' +
        '<iframe class="ws-frame" id="wsFrame" sandbox="allow-scripts allow-forms allow-modals" title="' + name + '" src="' + esc(wsUrl(rel)) + '"></iframe>';
      $('#wsRun').onclick = () => { $('#wsFrame').src = wsUrl(rel) + '?r=' + Date.now(); };
      $('#wsInspect3D').onclick = () => { window.open(inspectorUrl, '_blank', 'noopener'); };
      return;
    }
    if (kind === 'image') {
      box.innerHTML = '<div class="ws-pv-bar"><span class="ws-pv-name">' + name + '</span>' +
        '<a class="ws-btn" target="_blank" rel="noopener" href="' + esc(wsUrl(rel)) + '">' + esc(t('openTab')) + '</a></div>' +
        '<div class="ws-img-wrap"><img alt="' + name + '" src="' + esc(wsUrl(rel)) + '"></div>';
      return;
    }
    box.innerHTML = '<div class="ws-empty">…</div>';
    try {
      const r = await req('/api/ws/file?path=' + enc(joinRoot(rel)));
      if (seq !== pvSeq) return;
      if (!r.ok) throw new Error(await errText(r));
      if (r.headers.get('X-Aultrai-Binary') === '1') {
        box.innerHTML = '<div class="ws-empty">' + esc(t('binary')) + ' · <a href="' + esc(wsUrl(rel)) + '" download>' + esc(name) + '</a></div>';
        return;
      }
      let text = await r.text();
      if (seq !== pvSeq) return;
      const cut = text.length > 65536;
      if (cut) text = text.slice(0, 65536);
      const lines = text.split('\n');
      box.innerHTML = '<div class="ws-pv-bar"><span class="ws-pv-name">' + name + '</span>' +
        (cut ? '<span class="ws-trunc">' + esc(t('truncated')) + '</span>' : '') + '</div>' +
        '<pre class="ws-code">' + lines.map((l, i) => '<span class="ws-ln">' + (i + 1) + '</span>' + (esc(l) || ' ')).join('\n') + '</pre>';
    } catch (e) {
      if (seq === pvSeq) box.innerHTML = '<div class="ws-error">' + esc(e.message || String(e)) + '</div>';
    }
  }

  /* -------------------------------------------------------------- actions */
  async function writeFile(full, body) {
    const r = await req('/api/ws/file?path=' + enc(full), {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: body
    });
    if (!r.ok) throw new Error(await errText(r));
  }
  async function newFile() {
    if (!convId) return;
    const name = prompt(t('newFileName'), 'index.html');
    if (!name || !name.trim()) return;
    let full;
    try { full = AulWs.resolve(convId, (state.folder ? state.folder + '/' : '') + name.trim()); }
    catch (e) { return toast(e.message, true); }
    try { await writeFile(full, ''); }
)HTML"
R"HTML(    catch (e) { return toast(e.message, true); }
    const rel = relOf(full);
    await refresh(); notifyChanged(full); openTab(rel);
  }
  async function newFolder() {
    if (!convId) return;
    const name = prompt(t('newFolderName'), 'folder');
    if (!name || !name.trim()) return;
    let full;
    try { full = AulWs.resolve(convId, (state.folder ? state.folder + '/' : '') + name.trim()); }
    catch (e) { return toast(e.message, true); }
    try {
      const r = await req('/api/ws/mkdir?path=' + enc(full), { method: 'POST' });
      if (!r.ok) throw new Error(await errText(r));
      state.folder = relOf(full); saveState();
      await refresh(); notifyChanged(full);
    } catch (e) { toast(e.message, true); }
  }
  async function upload(file) {
    if (!file || !convId) return;
    const full = AulWs.resolve(convId, (state.folder ? state.folder + '/' : '') + file.name);
    try { await writeFile(full, await file.arrayBuffer()); await refresh(); notifyChanged(full); }
    catch (e) { toast(e.message, true); }
    const inp = $('#wsUpload'); if (inp) inp.value = '';
  }
  async function loadTrash() {
    const box = $('#wsTree'); if (!box) return;
    try {
      const r = await req('/api/ws/trash');
      if (!r.ok) throw new Error(await errText(r));
      const j = await r.json();
      const items = Array.isArray(j.entries) ? j.entries : [];
      box.innerHTML = '<button type="button" class="ws-btn ws-back" id="wsBack">← ' + esc(t('back')) + '</button>' +
        (items.length ? items.map((e) => '<div class="ws-row"><span class="ws-glyph">' + (e.dir ? '▭' : '·') + '</span>' +
          '<span class="ws-name">' + esc(e.path) + '</span><button type="button" class="ws-btn ws-small" data-restore="' + esc(e.path) + '">' + esc(t('restore')) + '</button></div>').join('') :
          '<div class="ws-empty">' + esc(t('trashEmpty')) + '</div>');
      $('#wsBack').onclick = () => { trash = false; refresh(); };
      box.querySelectorAll('[data-restore]').forEach((b) => {
        b.onclick = async () => {
          try {
            const rr = await req('/api/ws/restore?name=' + enc(b.dataset.restore), { method: 'POST' });
            if (!rr.ok) throw new Error(await errText(rr));
            loadTrash(); refresh();
          } catch (e) { toast(e.message, true); }
        };
      });
    } catch (e) { box.innerHTML = '<div class="ws-error">' + esc(e.message || String(e)) + '</div>'; }
  }

  /* ----------------------------------------------------------------- wire */
  function init() {
    build();
    if (!pane) return;
    lang = settings().lang === 'sk' ? 'sk' : 'en';
    convId = (window.AultraiConv && window.AultraiConv.id()) || '';
    state = convId ? stateFor(convId, true) : null;
    if (state && convId) { $('#wsFolder').textContent = root() + '/'; }
    if (state && state.open && convId) setOpen(true);
    else pressed(false);

    window.addEventListener('aultrai:ws-toggle', () => {
      if (!state) return;
      setOpen(!state.open);
    });
    window.addEventListener('aultrai:conv-changed', (e) => onConv(e.detail && e.detail.id));
    window.addEventListener('aultrai:lang-changed', () => {
      lang = settings().lang === 'sk' ? 'sk' : 'en';
      pane.setAttribute('aria-label', t('workspace'));
      applyLabels(); renderTabs(); renderTree(); renderPreview();
    });
    window.addEventListener('aultrai:server-state', (e) => {
      const was = online;
      online = !!(e.detail && e.detail.online);
      if (!state || !state.open) return;
      if (!online) renderError('');
      else if (!was) refresh();
    });
    window.addEventListener('aultrai:ws-changed', (e) => {
      if (!state || !state.open || !convId) return;
      const rel = relOf((e.detail && e.detail.path) || '');
      refresh().then(() => { if (rel && state.tabs.includes(rel) && state.active === rel) renderPreview(); });
    });
    window.addEventListener('resize', () => { if (state && state.open) applyWidth(); });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();

</script>
</body>
</html>






)HTML";

const char* kMcpCatalogJson =
R"JSON([
  {
    "id": "filesystem",
    "name": "Filesystem",
    "command": "npx",
    "args": [
      "-y",
      "@modelcontextprotocol/server-filesystem",
      "."
    ],
    "verified": true,
    "prefill_only": true
  },
  {
    "id": "memory",
    "name": "Memory",
    "command": "npx",
    "args": [
      "-y",
      "@modelcontextprotocol/server-memory",
      "."
    ],
    "verified": true,
    "prefill_only": true
  },
  {
    "id": "fetch",
    "name": "Fetch",
    "command": "uv",
    "args": [
      "run",
      "mcp-server-fetch"
    ],
    "verified": true,
    "prefill_only": true
  },
  {
    "id": "git",
    "name": "Git",
    "command": "uv",
    "args": [
      "run",
      "mcp-server-git"
    ],
    "verified": true,
    "prefill_only": true
  },
  {
    "id": "time",
    "name": "Time",
    "command": "uv",
    "args": [
      "run",
      "mcp-server-time"
    ],
    "verified": true,
    "prefill_only": true
  },
  {
    "id": "sequential",
    "name": "Sequential Thinking",
    "command": "npx",
    "args": [
      "-y",
      "@modelcontextprotocol/server-sequential-thinking"
    ],
    "verified": true,
    "prefill_only": true
  },
  {
    "id": "github",
    "name": "GitHub",
    "command": "npx",
    "args": [
      "-y",
      "@modelcontextprotocol/server-github"
    ],
    "verified": true,
    "prefill_only": true
  },
  {
    "id": "everything",
    "name": "Everything",
    "command": "npx",
    "args": [
      "-y",
      "@modelcontextprotocol/server-everything",
      "."
    ],
    "verified": true,
    "prefill_only": true
  }
]
)JSON";

} // namespace aul
