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
  --bg:#f4f5fb;
  --bg-2:#eef0fa;
  --panel:#ffffff;
  --panel-2:#f8fafc;
  --ink:#121420;
  --ink-2:#3b3f52;
  --muted:#7a8099;
  --line:#e7e9f4;
  --line-2:#dde0ef;
  --accent:#1f6feb;
  --accent-2:#0891b2;
  --accent-ink:#ffffff;
  --danger:#ef5b6b;
  --ok:#17b26a;
  --bubble:#1f6feb;
  --radius:18px;
  --shadow:0 10px 30px rgba(15,23,32,.08), 0 2px 8px rgba(15,23,32,.04);
  --shadow-sm:0 2px 8px rgba(15,23,32,.06);
  --mono:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace;
}
*{box-sizing:border-box}
html,body{height:100%}
body{
  margin:0;color:var(--ink);
  background:
    radial-gradient(1100px 600px at 8% -10%, #dbe7ff 0%, transparent 60%),
    radial-gradient(900px 500px at 100% 0%, #d7f1f7 0%, transparent 55%),
    linear-gradient(180deg, var(--bg) 0%, var(--bg-2) 100%);
  font:15px/1.55 ui-sans-serif,system-ui,"Segoe UI",Roboto,"Segoe UI Emoji",sans-serif;
}
#bg{position:fixed;inset:0;width:100%;height:100%;z-index:0;pointer-events:none}
.app{position:relative;z-index:1}
body::before,body::after{
  content:"";position:fixed;border-radius:50%;pointer-events:none;z-index:0;
  filter:blur(90px);opacity:.55;
}
body::before{
  width:520px;height:520px;left:-160px;top:-180px;
  background:radial-gradient(circle,#0891b2 0%,#1d4ed8 55%,transparent 72%);
  animation:drift1 28s ease-in-out infinite alternate;
}
body::after{
  width:620px;height:620px;right:-200px;bottom:-240px;
  background:radial-gradient(circle,#0891b2 0%,#06b6d4 55%,transparent 72%);
  animation:drift2 34s ease-in-out infinite alternate;
}
@keyframes drift1{
  0%{transform:translate3d(0,0,0) scale(1)}
  50%{transform:translate3d(60px,40px,0) scale(1.08)}
  100%{transform:translate3d(20px,90px,0) scale(1.02)}
}
@keyframes drift2{
  0%{transform:translate3d(0,0,0) scale(1)}
  50%{transform:translate3d(-70px,-40px,0) scale(1.06)}
  100%{transform:translate3d(-30px,-90px,0) scale(1.03)}
}
body.no-anim #bg,body.no-anim::before,body.no-anim::after{display:none}
.app{display:flex;height:100vh;padding:14px;gap:14px}

/* ---------------- sidebar ---------------- */
.side{
  width:286px;flex:0 0 286px;background:rgba(255,255,255,.78);
  border:1px solid rgba(255,255,255,.9);border-radius:22px;
  box-shadow:var(--shadow);backdrop-filter:blur(14px);
  display:flex;flex-direction:column;padding:16px;min-width:0
}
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
  width:100%;padding:11px 14px;border:0;border-radius:14px;cursor:pointer;
  color:#fff;font-weight:700;font-size:14px;
  background:linear-gradient(135deg,var(--accent) 0%, #0891b2 55%, var(--accent-2) 130%);
  box-shadow:0 10px 20px rgba(31,111,235,.25);
  transition:transform .12s ease, box-shadow .12s ease;
}
.new:hover{transform:translateY(-1px);box-shadow:0 14px 26px rgba(31,111,235,.3)}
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
.item .t{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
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
.main{flex:1;min-width:0;display:flex;flex-direction:column;background:rgba(255,255,255,.55);border:1px solid rgba(255,255,255,.9);border-radius:22px;box-shadow:var(--shadow);overflow:hidden}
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
.turn.user .bubble{background:linear-gradient(135deg,var(--bubble),#0891b2);color:#fff;border-radius:18px 18px 6px 18px;padding:11px 14px;box-shadow:0 10px 22px rgba(31,111,235,.2)}
.turn.assistant .bubble{background:var(--panel);border:1px solid var(--line);border-radius:18px 18px 18px 6px;padding:13px 16px;box-shadow:var(--shadow-sm)}
.bubble .body{white-space:pre-wrap;word-break:break-word}
.bubble .body p{margin:.35em 0}
.bubble .body h1,.bubble .body h2,.bubble .body h3{margin:.6em 0 .3em;font-size:1.05em}
.bubble .body code{font-family:var(--mono);font-size:.9em;background:#f1f2fa;border:1px solid var(--line);border-radius:6px;padding:1px 5px}
.turn.user .bubble .body code{background:rgba(255,255,255,.18);border-color:rgba(255,255,255,.25)}
.bubble .body pre{background:#f7f9fc;border:1px solid var(--line);border-radius:12px;padding:12px 14px;overflow:auto;margin:.6em 0;white-space:pre;font:12.5px/1.55 var(--mono)}
.turn.user .bubble .body pre{background:rgba(255,255,255,.14);border-color:rgba(255,255,255,.22);color:#fff}

.think{margin:0 0 10px;border:1px solid var(--line);background:var(--panel-2);border-radius:12px;overflow:hidden}
.think summary{list-style:none;cursor:pointer;padding:8px 12px;font-size:12px;color:var(--muted);display:flex;align-items:center;gap:8px;user-select:none}
.think summary::-webkit-details-marker{display:none}
.think summary::before{content:"▸";color:#a6abc4;transition:transform .15s}
.think[open] summary::before{transform:rotate(90deg)}
.think pre{margin:0;padding:0 14px 12px;white-space:pre-wrap;word-break:break-word;font:12.5px/1.55 var(--mono);color:#6f7488}
)HTML"
R"HTML(.trace{margin:0 0 10px;border:1px solid var(--line);border-radius:12px;background:var(--panel-2);padding:8px 10px;font-size:12px;color:var(--muted)}
.trace summary{cursor:pointer;font-weight:600;color:var(--ink-2);font-size:12px}
.trace .t-row{margin:6px 0 0;padding-top:6px;border-top:1px dashed var(--line)}
.trace code{font-family:var(--mono);color:var(--accent);background:transparent;border:0;padding:0}
.trace .args{color:var(--ink-2);word-break:break-all}
.trace pre{margin:4px 0 0;padding:0;white-space:pre-wrap;font:11.5px/1.45 var(--mono);color:var(--muted);max-height:160px;overflow:auto;border:0;background:transparent}
.meta-line{margin-top:10px;font-size:11.5px;color:var(--ink-2);font-variant-numeric:tabular-nums;display:inline-flex;align-items:center;gap:8px;border:1px solid var(--line);border-radius:999px;padding:3px 12px;background:var(--panel-2);white-space:nowrap;max-width:100%;overflow:hidden;text-overflow:ellipsis}
.meta-line:empty{display:none}
body.dark .meta-line{background:#0d131a;border-color:#1b222b}
.empty{height:100%;display:grid;place-items:center;text-align:center;color:var(--muted)}
.empty .big{font-size:26px;font-weight:800;color:var(--ink);letter-spacing:-.02em;margin-bottom:6px}
.empty .logo-lg{width:74px;height:74px;border-radius:22px;margin:0 auto 18px;box-shadow:0 18px 40px rgba(31,111,235,.25)}

/* ---------------- composer ---------------- */
.composer{padding:10px 20px 16px;background:linear-gradient(180deg,transparent,rgba(255,255,255,.75) 30%)}
.box{max-width:860px;margin:0 auto;background:var(--panel);border:1px solid var(--line);border-radius:18px;box-shadow:var(--shadow);padding:10px 10px 8px}
.box:focus-within{border-color:#9cc0ff;box-shadow:0 12px 30px rgba(31,111,235,.14)}
textarea{width:100%;border:0;outline:0;resize:none;background:transparent;color:var(--ink);font:15px/1.55 inherit;padding:8px 8px 4px;max-height:220px;min-height:28px}
.box-row{display:flex;align-items:center;gap:8px;padding:4px 4px 0}
.tool{border:0;background:#f2f3fb;color:var(--ink-2);border-radius:10px;padding:7px 10px;font-size:12.5px;cursor:pointer}
.tool:hover{background:#e9eaf8}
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
  .side{position:fixed;left:8px;top:8px;bottom:8px;z-index:10;transform:translateX(-110%);transition:transform .2s}
  .side.open{transform:none}
)HTML"
R"HTML(  .bubble{max-width:92%}
}

/* ---------------- dark (default) ---------------- */
body.dark{
  --bg:#0a0d12; --bg-2:#0d1117; --panel:#11161d; --panel-2:#0d131a;
  --ink:#e6edf3; --ink-2:#c2ccd6; --muted:#8b949e;
  --line:#21262d; --line-2:#30363d; --accent:#2f81f7; --accent-2:#39d2c0;
  --bubble:#1f6feb;
  --shadow:0 12px 32px rgba(0,0,0,.45), 0 2px 8px rgba(0,0,0,.3);
  --shadow-sm:0 2px 8px rgba(0,0,0,.35);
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
body.dark .box{background:#11161d;border-color:#21262d}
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

</style>
</head>
<body class="dark">
<canvas id="bg"></canvas>
<div class="app">
  <aside class="side">
    <div class="brand">
      <img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxMjggMTI4IiBmaWxsPSJub25lIj4KICA8ZGVmcz4KICAgIDxsaW5lYXJHcmFkaWVudCBpZD0iZzEiIHgxPSIxNiIgeTE9IjExMiIgeDI9IjExMiIgeTI9IjE2IiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+CiAgICAgIDxzdG9wIHN0b3AtY29sb3I9IiMxZDRlZDgiLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIuNTUiIHN0b3AtY29sb3I9IiMwODkxYjIiLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjMDg5MWIyIi8+CiAgICA8L2xpbmVhckdyYWRpZW50PgogICAgPGxpbmVhckdyYWRpZW50IGlkPSJnMiIgeDE9IjQwIiB5MT0iOTYiIHgyPSI5MiIgeTI9IjM2IiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+CiAgICAgIDxzdG9wIHN0b3AtY29sb3I9IiNmZmZmZmYiIHN0b3Atb3BhY2l0eT0iLjk4Ii8+CiAgICAgIDxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2ZmZmZmZiIgc3RvcC1vcGFjaXR5PSIuODIiLz4KICAgIDwvbGluZWFyR3JhZGllbnQ+CiAgPC9kZWZzPgogIDxyZWN0IHg9IjgiIHk9IjgiIHdpZHRoPSIxMTIiIGhlaWdodD0iMTEyIiByeD0iMzAiIGZpbGw9InVybCgjZzEpIi8+CiAgPHBhdGggZD0iTTY0IDMwIEw5MiA5NCBINzkgTDY0IDU3IEw0OSA5NCBIMzYgWiIgZmlsbD0idXJsKCNnMikiLz4KICA8cGF0aCBkPSJNNTQgNzggSDc0IiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1vcGFjaXR5PSIuNTUiIHN0cm9rZS13aWR0aD0iNiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIi8+CiAgPGNpcmNsZSBjeD0iMTAwIiBjeT0iMjgiIHI9IjciIGZpbGw9IiNmZmZmZmYiIGZpbGwtb3BhY2l0eT0iLjkiLz4KPC9zdmc+Cg==" alt="" class="logo">
      <div>
        <div class="wordmark" aria-label="Aultra AI">
          <span class="wm-a">A</span><span class="wm-ultra">ultra</span><span class="wm-ai">AI</span>
        </div>
        <div class="tag">ultra AI</div>
        <a class="fc-badge" href="https://forcecode.sk" target="_blank" rel="noopener" title="FORCECODE"><span class="fc-mark">F</span>FORCECODE</a>
      </div>
    </div>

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
  </aside>

  <div class="main">
    <header class="top">
)HTML"
R"HTML(      <button id="menu" class="icon-btn" title="Konverzácie">☰</button>
      <div class="crumb">
        <span class="chip clickable" id="modelName" title="Models">-</span>
        <span class="chip ghost" id="ctxChip">ctx -</span>
      </div>
      <button id="modelsBtn" class="chip ghost" data-i18n="modelsShort">Models</button>
      <button id="lang" class="chip" title="Language">EN</button>
      <div class="spacer"></div>
      <div class="metrics" id="metrics">—</div>
    </header>

    <div class="load-banner" id="loadBanner" hidden>
      <div class="lb-spin"></div>
      <div class="lb-body">
        <div class="lb-title" id="loadBannerText">Loading model…</div>
        <div class="lb-bar"><i></i></div>
      </div>
    </div>

    <main class="chat" id="chat"></main>

    <footer class="composer">
      <div class="ctxbar" id="ctxBar">
        <span class="ctxmsg">Kontext sa blíži k limitu — čo ďalej?</span>
        <button class="chip" id="ctxGrow">Zvýšiť kontext</button>
        <button class="chip" id="ctxCompact">Kompaktovať kontext</button>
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
          <div class="spacer"></div>
          <button class="stop" id="stop" disabled>Stop</button>
          <button class="send" id="send">Poslať <span class="arrow">↗</span></button>
        </div>
      </div>
      <div class="hint" id="hint"></div>
    </footer>
  </div>
</div>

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
      <label class="field"><span>max tokens</span><input id="maxtok" type="number" value="5120"></label>
    </div>

    <label class="switch"><input type="checkbox" id="nothink"><span>no-think</span></label>
    <label class="switch"><input type="checkbox" id="raw"><span>raw (bez chat šablóny)</span></label>
    <label class="switch"><input type="checkbox" id="anim" checked><span data-i18n="anim">Animované pozadie</span></label>
    <label class="switch"><input type="checkbox" id="dark" checked><span data-i18n="dark">Dark theme</span></label>

    <div class="tools-head">
      <b data-i18n="tools">Tools</b>
      <span data-i18n="toolsNote">Model ich môže volať počas odpovede.</span>
    </div>
    <label class="switch"><input type="checkbox" id="toolFetch"><span>fetch_url <em>– načíta URL (server)</em></span></label>
    <label class="switch"><input type="checkbox" id="toolSearch"><span>web_search <em>– DuckDuckGo</em></span></label>
    <label class="switch"><input type="checkbox" id="toolTime"><span>get_time <em>– aktuálny čas</em></span></label>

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

    <button class="pick-btn" id="pickModel" data-i18n="openModelFile">Open model file…</button>
    <div class="muted-note" id="pickHint"></div>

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

    <div class="models-dir-row ctx-row">
      <label class="field grow">
        <span><span data-i18n="context">Context</span> · <b id="ctxSliderVal">16k</b></span>
        <input id="ctxSlider" type="range" min="4096" max="1048576" step="4096" value="16384">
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
        <div class="mc-meta" data-i18n="qwenNote">Architecture qwen4exp is supported. Choose a quant that fits your AMD VRAM/RAM (~25–60 GB: Q2_K..Q8_0). No auto-download; MTP is not enabled yet and context is limited by memory — run --info first.</div>
      </div>
      <a class="chip ghost" href="https://huggingface.co/mradermacher/Qwen4-35B-A3B-GGUF" target="_blank" rel="noopener" data-i18n="openLink">Open</a>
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
    temp: 0.7, topk: 40, topp: 0.9, maxtok: 5120, ctx: 16384,
    weightsRam: 100,
    nothink: true, raw: false, lang: 'en', anim: true, theme: 'dark',
    modelsDir: '',
    tools: { fetch: true, search: true, time: true }
  };

  const I18N = {
    en: {
      new: 'New conversation', ph: 'Type a message…   Enter = send, Shift+Enter = new line',
      send: 'Send', stop: 'Stop', attach: 'Attach', thinking: 'Reasoning',
      emptyTitle: 'How can I help?', emptySub: 'The local model runs on this machine.<br>Type a task or attach an image.',
      settings: 'Settings', settingsNote: 'Everything is stored locally in this browser.',
      api: 'API server', model: 'model', load: 'Load model', reset: 'Reset defaults', save: 'Save',
      attachNote: 'text model – only the file name is sent', noReq: 'no requests yet',
      newTitle: 'New conversation', serverDown: 'server offline', loadError: 'Could not load the model:', anim: 'Animated background', dark: 'Dark theme',
)HTML"
R"HTML(      search: 'Search conversations…', pin: 'Pin to top', unpin: 'Unpin', del: 'Delete conversation',
      delConfirm: 'Click again to delete', noResults: 'No matching conversations',
      modelsShort: 'Models', modelsTitle: 'Models',
      modelsNote: 'Pick a GGUF file on this machine and load it into the engine.',
      modelsDir: 'Models folder', scan: 'Scan', refresh: 'Refresh',
      modelPath: 'Absolute path (fallback)', loadPath: 'Load',
      plePath: 'N-gram/PLE shard (optional, --ple)', openPleFile: 'Open',
      pleHint: 'For split Qwen4 GGUFs, also pick the n-gram shard. Without it the model will not load.',
      openModelFile: 'Open model file…', advanced: 'Advanced: scan a folder',
      pickFailed: 'Could not open the file dialog:',
      needServedUi: 'Open the engine-served UI (http://127.0.0.1:8080/), not file://',
      pathRequired: 'Enter an absolute model path first.',
      firstRunNote: 'First run: open one GGUF file. No folder setup is required.',
      qwenNote: 'Architecture qwen4exp is supported. Choose a quant that fits your AMD VRAM/RAM (~25–60 GB: Q2_K..Q8_0). No auto-download; MTP is not enabled yet and context is limited by memory — run --info first.',
      openLink: 'Open',
      amdOnly: 'Vulkan compute is AMD (RADV) only; NVIDIA is not supported.',
      manageModels: 'Manage models',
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
      new: 'Nová konverzácia', ph: 'Napíš správu…   Enter = odoslať, Shift+Enter = nový riadok',
      send: 'Poslať', stop: 'Stop', attach: 'Príloha', thinking: 'Rozmýšľanie',
      emptyTitle: 'Ako ti môžem pomôcť?', emptySub: 'Lokálny model beží priamo na tomto stroji.<br>Napíš zadanie alebo prilož obrázok.',
      settings: 'Nastavenia', settingsNote: 'Všetko sa ukladá lokálne v tomto prehliadači.',
      api: 'API server', model: 'model', load: 'Načítať model', reset: 'Obnoviť predvolené', save: 'Uložiť',
      attachNote: 'textový model – odošle sa len názov', noReq: 'zatiaľ 0 požiadaviek',
      newTitle: 'Nová konverzácia', serverDown: 'server nedostupný', loadError: 'Model sa nepodarilo načítať:', anim: 'Animované pozadie', dark: 'Tmavá téma',
      search: 'Hľadať v konverzáciách…', pin: 'Pripnúť na vrch', unpin: 'Odopnúť', del: 'Zmazať konverzáciu',
      delConfirm: 'Klikni znova pre zmazanie', noResults: 'Žiadne zodpovedajúce konverzácie',
      modelsShort: 'Modely', modelsTitle: 'Modely',
      modelsNote: 'Vyber GGUF súbor na tomto počítači a načítaj ho do enginu.',
      modelsDir: 'Priečinok s modelmi', scan: 'Skenovať', refresh: 'Obnoviť',
      modelPath: 'Absolútna cesta (záložná možnosť)', loadPath: 'Načítať',
      plePath: 'N-gram/PLE shard (voliteľné, --ple)', openPleFile: 'Otvoriť',
      pleHint: 'Pri delených Qwen4 GGUF súboroch vyber aj n-gram shard. Bez neho sa model nenačíta.',
      openModelFile: 'Otvoriť model…', advanced: 'Pokročilé: skenovať priečinok',
      pickFailed: 'Nepodarilo sa otvoriť dialóg súboru:',
      needServedUi: 'Otvor UI z enginu (http://127.0.0.1:8080/), nie file://',
      pathRequired: 'Najprv zadaj absolútnu cestu k modelu.',
      firstRunNote: 'Prvé spustenie: otvor jeden GGUF súbor. Nastavenie priečinka nie je potrebné.',
      qwenNote: 'Architektúra qwen4exp je podporovaná. Vyber kvantizáciu, ktorá sa zmestí do AMD VRAM/RAM (~25–60 GB: Q2_K..Q8_0). Bez automatického sťahovania; MTP zatiaľ nie je zapnuté a kontext je limitovaný pamäťou — najprv spusti --info.',
      openLink: 'Otvoriť',
      amdOnly: 'Vulkan compute je len pre AMD (RADV); NVIDIA nie je podporovaná.',
      manageModels: 'Spravovať modely',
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
    $('#lang').textContent = settings.lang === 'sk' ? 'SK' : 'EN';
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
    renderApiChip();
  }

  // Settings migration: v6 gives the thinking model a 5k-token default output
  // budget (512 cut long answers mid-sentence; 8k wasted KV on typical chats).
  // v7 defaults to direct answers: on a local iGPU a thinking pass can take
  // minutes before the first visible word; reasoning stays opt-in in settings.
  // v8: 16k default context, adjustable with the slider in the Models modal.
  // v9: weights-in-RAM slider (10–100%); the rest streams from disk.
  const SET_VER = 9;
  let storedSet = safeParse(localStorage.getItem(LS_SET), {});
  if ((storedSet.ver || 0) < SET_VER)
    storedSet = { ...storedSet, nothink: true, maxtok: 5120, ctx: 16384, weightsRam: 100, ver: SET_VER };
  let settings = { ...DEFAULTS, ...storedSet, ver: SET_VER };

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
  let ctxLimit = 0, modelId = '', modelPath = ''; // 0 = let the server auto-size ctx
  let weightsRamLimit = 0; // 0 = unknown; fall back to settings.weightsRam
  let models = [], modelsDir = '', selectedPath = '';
  let loadInfo = null, loading = false;
  let firstRunChecked = false;
  let lastLoadPath = '';

  function safeParse(s, d) { try { return JSON.parse(s) || d; } catch { return d; } }
  function uid() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 7); }
  function saveChats() { localStorage.setItem(LS_CHATS, JSON.stringify(chats)); }
  function saveSettings() { localStorage.setItem(LS_SET, JSON.stringify(settings)); }
  function current() { return chats.find(c => c.id === active) || null; }

  /* ---------------------------------------------------------------- markdown */
  function esc(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
  function md(text) {
    const parts = String(text || '').split(/```/);
    let out = '';
    for (let i = 0; i < parts.length; i++) {
      if (i % 2 === 1) {
        const body = parts[i].replace(/^[a-zA-Z0-9_+-]*\n/, '');
        out += '<pre><code>' + esc(body.replace(/\n$/, '')) + '</code></pre>';
      } else {
        let t = esc(parts[i]);
        t = t.replace(/`([^`\n]+)`/g, '<code>$1</code>');
        t = t.replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>');
        t = t.replace(/^### (.+)$/gm, '<h3>$1</h3>');
        t = t.replace(/^## (.+)$/gm, '<h2>$1</h2>');
        t = t.replace(/^# (.+)$/gm, '<h1>$1</h1>');
        out += t;
      }
    }
    return out;
  }

  /* ---------------------------------------------------------------- chats */
  let chatQuery = '';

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
    const sorted = [...chats].sort((a, b) => {
      const pa = a.pinned ? 1 : 0, pb = b.pinned ? 1 : 0;
      if (pa !== pb) return pb - pa;          // pinned always on top
      return (b.updated || 0) - (a.updated || 0);
    });
)HTML"
R"HTML(    const shown = q ? sorted.filter(c => chatLabel(c).toLowerCase().includes(q)) : sorted;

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
    turn.innerHTML = '<div class="avatar"></div><div class="bubble"><div class="think" style="display:none"><details><summary>' + L().thinking + '</summary><pre></pre></details></div><div class="trace"></div><div class="body"></div><div class="typing" hidden><i></i><i></i><i></i></div><div class="chat-error" hidden></div><div class="meta-line"></div></div>';
    turn.querySelector('.avatar').textContent = msg.role === 'user' ? 'Ty' : 'A';
    if (msg.attach && msg.attach.length) {
      const wrap = document.createElement('div');
      wrap.className = 'msg-attach';
      wrap.innerHTML = msg.attach.map(a => a.thumb
        ? '<img src="' + a.thumb + '" alt="" title="' + esc(a.name) + '">'
        : '<span class="file">' + esc(a.name) + '</span>').join('');
      const bub = turn.querySelector('.bubble');
      bub.insertBefore(wrap, turn.querySelector('.body'));
    }
    updateTurn(turn, msg);
    return turn;
  }
  function renderChat() {
    const c = current();
    const pane = $('#chat');
    pane.innerHTML = '';
    if (!c || !c.msgs.length) {
      pane.innerHTML = '<div class="empty"><div><img class="logo-lg" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxMjggMTI4IiBmaWxsPSJub25lIj4KICA8ZGVmcz4KICAgIDxsaW5lYXJHcmFkaWVudCBpZD0iZzEiIHgxPSIxNiIgeTE9IjExMiIgeDI9IjExMiIgeTI9IjE2IiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+CiAgICAgIDxzdG9wIHN0b3AtY29sb3I9IiMxZDRlZDgiLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIuNTUiIHN0b3AtY29sb3I9IiMwODkxYjIiLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjMDg5MWIyIi8+CiAgICA8L2xpbmVhckdyYWRpZW50PgogICAgPGxpbmVhckdyYWRpZW50IGlkPSJnMiIgeDE9IjQwIiB5MT0iOTYiIHgyPSI5MiIgeTI9IjM2IiBncmFkaWVudFVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+CiAgICAgIDxzdG9wIHN0b3AtY29sb3I9IiNmZmZmZmYiIHN0b3Atb3BhY2l0eT0iLjk4Ii8+CiAgICAgIDxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iI2ZmZmZmZiIgc3RvcC1vcGFjaXR5PSIuODIiLz4KICAgIDwvbGluZWFyR3JhZGllbnQ+CiAgPC9kZWZzPgogIDxyZWN0IHg9IjgiIHk9IjgiIHdpZHRoPSIxMTIiIGhlaWdodD0iMTEyIiByeD0iMzAiIGZpbGw9InVybCgjZzEpIi8+CiAgPHBhdGggZD0iTTY0IDMwIEw5MiA5NCBINzkgTDY0IDU3IEw0OSA5NCBIMzYgWiIgZmlsbD0idXJsKCNnMikiLz4KICA8cGF0aCBkPSJNNTQgNzggSDc0IiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1vcGFjaXR5PSIuNTUiIHN0cm9rZS13aWR0aD0iNiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIi8+CiAgPGNpcmNsZSBjeD0iMTAwIiBjeT0iMjgiIHI9IjciIGZpbGw9IiNmZmZmZmYiIGZpbGwtb3BhY2l0eT0iLjkiLz4KPC9zdmc+Cg=="><div class="big">' + L().emptyTitle + '</div><div>' + L().emptySub + '</div></div></div><a class="empty-brand corner" href="https://forcecode.sk" target="_blank" rel="noopener"><span class="fc-mark">F</span> FORCECODE <em>forcecode.sk</em></a>';
      return;
    }
    for (const m of c.msgs) pane.appendChild(turnEl(m));
    pane.scrollTop = pane.scrollHeight;
  }

  function updateTurn(el, msg) {
    if (!el) return;
    const body = el.querySelector('.body');
    if (body) body.innerHTML = md(msg.display !== undefined ? msg.display : (msg.content || ''));
    const wrap = el.querySelector('.think');
    if (wrap) {
      if (msg.reasoning) {
        wrap.style.display = '';
        const pre = wrap.querySelector('pre');
        if (pre) pre.textContent = msg.reasoning;
        const det = wrap.querySelector('details');
        if (det && !wrap.dataset.opened) {
          det.open = true; // open once while thinking; the user can collapse it
          wrap.dataset.opened = '1';
        }
      } else {
        wrap.style.display = 'none';
      }
    }
    const tr = el.querySelector('.trace');
    if (tr) tr.innerHTML = traceHtml(msg.toolTrace);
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
    if (j.ctx) ctxLimit = j.ctx;
    if (typeof j.weights_ram === 'number') weightsRamLimit = j.weights_ram;
    syncCtxSlider(j.ctx || settings.ctx);
    syncWeightsSlider(typeof j.weights_ram === 'number' ? j.weights_ram : settings.weightsRam);
    if (j.models_dir) modelsDir = j.models_dir;
    $('#modelName').textContent = j.model || 'no model';
    $('#ctxChip').textContent = 'ctx ' + (j.ctx || '-');
    $('#sideModel').textContent = j.model || 'no model';
    $('#dot').classList.remove('bad');
    const bs = $('#buildStamp');
    if (bs) {
      const no = j.build_no ? j.build_no : 'dev';
      bs.textContent = 'build ' + no + (j.build_stamp && j.build_stamp !== 'dev' ? ' · ' + j.build_stamp : '');
    }
    updateLoadBanner(j.load);
    renderApiChip();
    if ($('#modelsModal').classList.contains('open')) syncConn(j);
  }

  async function loadModels() {
    try {
      const info = await getInfo();
      applyInfo(info);
      if (!firstRunChecked) {
        firstRunChecked = true;
        const idle = !info.load || info.load.state === 'idle' || info.load.state === 'error';
        // First screen when the deferred server has no model: the chooser.
        if (!info.model && idle && qs.get('models') !== '1' && qs.get('models') !== '0')
          setTimeout(openModels, 250);
      }
    } catch (e) {
      $('#dot').classList.add('bad');
      $('#sideModel').textContent = L().serverDown;
      $('#modelName').textContent = '-';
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
)HTML"
R"HTML(    if ($('#scanModels')) $('#scanModels').disabled = on;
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
    lastLoadPath = path;
    setLoading(true, path.split(/[\\/]/).pop());
    try {
      const r = await fetch(settings.api + '/api/load', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: path,
          ctx: wantCtx || settings.ctx || 16384,
          weights_ram: wantWeightsRam ?? settings.weightsRam ?? 100,
          ple: (plePathInput && plePathInput.value || '').trim() || undefined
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
        if (hint) hint.textContent = m && !m.supported ? (m.reason || '') : '';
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
      if (!tot || !tot.requests) { $('#metrics').textContent = tr.noReq; return; }
      $('#metrics').textContent = `ttft ${last.ttft_ms.toFixed(0)} ms · prefill ${last.prefill_tps.toFixed(0)} t/s · decode ${last.decode_tps.toFixed(1)} t/s  ·  ${tot.requests} req / ${tot.tokens_out} tok`;
    } catch { $('#metrics').textContent = '—'; }
  }

  /* ---------------------------------------------------------------- attachment */
  // Files come from three places: the attach button, drag & drop anywhere in the
  // window, and Ctrl+V from the clipboard. They are kept in memory only (the
  // model is text-only, so just the file names go into the prompt).
  function renderAttach() {
    const p = $('#attachPreview');
    if (!attached.length) { p.style.display = 'none'; p.innerHTML = ''; return; }
    p.style.display = 'flex';
    p.innerHTML = attached.map((a, i) =>
      '<div class="attach-chip">' + (a.url ? '<img src="' + a.url + '" alt="">' : '<span class="doc"></span>') +
      '<span class="nm">' + esc(a.name) + '</span>' +
      '<button class="x" data-i="' + i + '" title="Odobrat">×</button></div>').join('');
    p.querySelectorAll('button.x').forEach(b => {
      b.onclick = () => {
        const i = +b.dataset.i;
        if (attached[i] && attached[i].url) URL.revokeObjectURL(attached[i].url);
        attached.splice(i, 1);
        renderAttach();
)HTML"
R"HTML(      };
    });
  }
  function addFiles(files) {
    for (const f of files) {
      if (!f) continue;
      const isImg = /^image\//.test(f.type || '');
      const name = f.name || ('clipboard-' + new Date().toISOString().replace(/[:.]/g, '-') + '.png');
      attached.push({ name, url: isImg ? URL.createObjectURL(f) : null });
    }
    renderAttach();
  }
  $('#attach').onclick = () => $('#file').click();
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
      .map(it => it.getAsFile()).filter(Boolean);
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
      else out.push({ role: m.role, content: m.content });
    }
    return out;
  }

  function enabledTools() {
    const t = settings.tools || {};
    return [
      t.fetch && { type: 'function', function: { name: 'fetch_url', description: 'Fetch a URL from the internet and return its text content.', parameters: { type: 'object', properties: { url: { type: 'string', description: 'Full http(s) URL' } }, required: ['url'] } } },
      t.search && { type: 'function', function: { name: 'web_search', description: 'Search the web (DuckDuckGo) and return result snippets as text.', parameters: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] } } },
      t.time && { type: 'function', function: { name: 'get_time', description: 'Return the current local date and time.', parameters: { type: 'object', properties: {} } } }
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

  async function runTool(tc) {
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
      const r = await fetch(settings.api + '/api/search?q=' + encodeURIComponent(args.query || ''), { signal: withTimeout() });
      return stripHtml(await r.text()).slice(0, 12000);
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
)HTML"
R"HTML(      const s = (j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content) || '';
      if (s.trim()) return s.trim() + '\n\n[plny vystup nastroja je v trace paneli]';
    } catch (e) {
      if (e.name === 'AbortError') throw e;
      /* fall through */
    }
    return text.slice(0, 4000);
  }

  async function toolLoop(c, assistant, el) {
    const tools = enabledTools();
    const sk = settings.lang === 'sk';
    const sysText = (sk
      ? 'Si slovensky asistent. Vzdy odpovedaj po slovensky, aj ked je kontext alebo historia v anglictine. ' +
        'Bud strucny a konkretny. Ak potrebujes aktualne informacie alebo internet, pouzi nastroje fetch_url a web_search.\n\n' +
        'Priklady:\nOtazka: Je jablko zelenina?\nOdpoved: Nie, jablko je ovocie - vyvija sa z kvetu a obsahuje semienka.\n\n' +
        'Otazka: Ake je hlavne mesto Slovenska?\nOdpoved: Hlavne mesto Slovenska je Bratislava.'
      : 'Answer in the language of the user\'s last message; if it is Slovak, answer in Slovak. Be concise and concrete. ' +
        'If you need current information or internet access, call fetch_url / web_search.\n\n' +
        'Examples:\nQ: Je jablko zelenina?\nA: Nie, jablko je ovocie - vyvija sa z kvetu a obsahuje semienka.\n\n' +
        'Q: What is the capital of Slovakia?\nA: Bratislava.');
    const msgs = [{ role: 'system', content: sysText }];
    for (const m of c.msgs) {
      if (m === assistant) continue;
      if (m.role === 'assistant' && m.reasoning) msgs.push({ role: 'assistant', content: m.reasoning + '</think>\n\n' + m.content });
      else msgs.push({ role: m.role, content: m.content });
    }
    const t0 = performance.now();
    let ntok = 0;
    let label = 'preparing…';
    const timer = setInterval(() => {
      if (!assistant.metrics)
        el.querySelector('.meta-line').textContent = label + ' · ' + ((performance.now() - t0) / 1000).toFixed(0) + ' s';
    }, 500);
    const seenTools = new Set();
    try {
    for (let round = 0; round < 3; round++) {
      if (!ctrl || ctrl.signal.aborted) return;
      label = round ? 'tool round ' + (round + 1) : 'preparing…';
      $('#hint').textContent = round ? 'tool round ' + (round + 1) + '…' : '…';
      const res = await fetch(settings.api + '/v1/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: 'x', messages: msgs, tools, tool_choice: 'auto',
          max_tokens: settings.maxtok, temperature: settings.temp,
          top_p: settings.topp, top_k: settings.topk, stream: true,
          no_think: !!settings.nothink
        }),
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
          if (met) { assistant.metrics = met; el.querySelector('.meta-line').textContent = metricsLine(met); updateCtx(met); }
          if (!ch) continue;
          const d = ch.delta || {};
          if (d.reasoning_content) { assistant.reasoning += d.reasoning_content; updateTurn(el, assistant); }
          if (d.content) {
            assistant.content += d.content; ntok++;
            const dt = (performance.now() - t0) / 1000;
            $('#hint').textContent = ntok + ' tok · ' + (ntok / dt).toFixed(1) + ' t/s';
            updateTurn(el, assistant);
          }
          if (d.tool_calls) for (const tc of d.tool_calls) {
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
      tcs = tcs.filter(Boolean);
      if (!tcs.length) return;
      msgs.push({ role: 'assistant', content: assistant.content || '', tool_calls: tcs });
      for (const tc of tcs) {
        const tname = (tc.function && tc.function.name) || 'tool';
        const callKey = tname + '|' + ((tc.function && tc.function.arguments) || '');
        if (seenTools.has(callKey)) {
          msgs.push({ role: 'tool', tool_call_id: tc.id,
                      content: 'This exact call was already made. Use the previous result and answer the user without tools.' });
          continue;
        }
        seenTools.add(callKey);
        label = '🔧 ' + tname + '…';
        $('#hint').textContent = label;
        const entry = { name: tname, args: (tc.function && tc.function.arguments) || '', result: null };
        if (!assistant.toolTrace) assistant.toolTrace = [];
        assistant.toolTrace.push(entry);
        updateTurn(el, assistant);
        let out;
        try { out = await runTool(tc); } catch (e) {
          if (e.name === 'AbortError') return;
          out = 'tool error: ' + e.message;
        }
        if (!ctrl || ctrl.signal.aborted) return;
        entry.result = out.slice(0, 4000);
        updateTurn(el, assistant);
        const forModel = await condenseToolResult(tname, out);
        if (!ctrl || ctrl.signal.aborted) return;
        msgs.push({ role: 'tool', tool_call_id: tc.id, content: forModel });
      }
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
    const res = await fetch(settings.api + '/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: history(c, assistant),
        n_predict: settings.maxtok, temp: settings.temp,
        top_k: settings.topk, top_p: settings.topp,
        no_think: settings.nothink, raw: settings.raw
      }),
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

    const names = attached.map(a => a.name);
    const text = raw + (names.length ? (raw ? '\n\n' : '') + '[prilozene subory: ' + names.join(', ') + ']' : '');
    const atts = [];
    for (const a of attached) atts.push({ name: a.name, thumb: a.url ? await makeThumb(a.url) : null });
    $('#input').value = '';
    autoGrow();
    for (const a of attached) if (a.url) URL.revokeObjectURL(a.url);
    attached = [];
    renderAttach();

    const user = { role: 'user', content: text, display: raw, attach: atts, reasoning: '' };
    c.msgs.push(user);
    c.title = titleOf(c);
    c.updated = Date.now();
    const assistant = { role: 'assistant', content: '', reasoning: '', toolTrace: [] };
    c.msgs.push(assistant);
    saveChats(); renderList(); renderChat();

    const el = $('#chat').lastElementChild;
    busy = true; $('#send').disabled = true; $('#stop').disabled = false;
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
    const assistant = c.msgs[c.msgs.length - 1];
    if (!assistant || assistant.role !== 'assistant') return;
    assistant.content = '';
    assistant.reasoning = '';
    assistant.error = '';
    delete assistant.metrics;
    updateTurn(el, assistant);
    busy = true; $('#send').disabled = true; $('#stop').disabled = false;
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
)HTML"
R"HTML(        busy = false; $('#send').disabled = loading; $('#stop').disabled = true; ctrl = null;
        if (el) el.classList.remove('streaming');
        updateTurn(el, assistant);
        c.updated = Date.now();
        saveChats(); renderList();
      }
    })();
  }

  /* ---------------------------------------------------------------- settings */
  function openSettings() {
    $('#api').value = settings.api;
    $('#temp').value = settings.temp;
    $('#topk').value = settings.topk;
    $('#topp').value = settings.topp;
    $('#maxtok').value = settings.maxtok;
    $('#nothink').checked = !!settings.nothink;
    $('#raw').checked = !!settings.raw;
    const tl = settings.tools || {};
    $('#toolFetch').checked = !!tl.fetch;
    $('#toolSearch').checked = !!tl.search;
    $('#toolTime').checked = !!tl.time;
    $('#anim').checked = settings.anim !== false;
    document.body.classList.toggle('no-anim', settings.anim === false);
    $('#dark').checked = settings.theme !== 'light';
    document.body.classList.toggle('dark', settings.theme !== 'light');
    $('#modal').classList.add('open');
  }
  $('#settings').onclick = openSettings;
  $('#closeSettings').onclick = () => $('#modal').classList.remove('open');
  $('#modal').onclick = (e) => { if (e.target.id === 'modal') $('#modal').classList.remove('open'); };
  $('#saveSettings').onclick = () => {
    settings = {
      api: ($('#api').value || DEFAULTS.api).replace(/\/+$/, ''),
      temp: +$('#temp').value, topk: +$('#topk').value,
      topp: +$('#topp').value, maxtok: +$('#maxtok').value,
      nothink: $('#nothink').checked, raw: $('#raw').checked,
      lang: settings.lang,
      anim: $('#anim').checked,
      theme: $('#dark').checked ? 'dark' : 'light',
      ctx: settings.ctx,
      weightsRam: settings.weightsRam,
      modelsDir: settings.modelsDir || '',
      tools: { fetch: $('#toolFetch').checked, search: $('#toolSearch').checked, time: $('#toolTime').checked }
    };
    document.body.classList.toggle('no-anim', settings.anim === false);
    document.body.classList.toggle('dark', settings.theme !== 'light');
    saveSettings();
    $('#modal').classList.remove('open');
    applyI18n(); loadModels(); pollMetrics();
  };
  $('#resetSettings').onclick = () => {
    settings = { ...DEFAULTS, lang: settings.lang }; saveSettings(); openSettings(); loadModels();
  };
  $('#lang').onclick = () => {
    settings.lang = settings.lang === 'sk' ? 'en' : 'sk';
    saveSettings(); applyI18n(); renderList(); renderChat();
    if ($('#modelsModal').classList.contains('open')) { renderModels(); syncConn(); }
    updateLoadBanner(loadInfo);
  };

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

  /* boot */
  if (!chats.length) newChat();
  else { renderList(); renderChat(); }
  applyI18n();
  document.body.classList.toggle('no-anim', settings.anim === false);
  document.body.classList.toggle('dark', settings.theme !== 'light');
  if (location.protocol === 'file:') detectStaticServer().then(loadModels);
  else loadModels();
  pollMetrics(); setInterval(pollMetrics, 2500);
  setInterval(loadModels, 5000);
  if (qs.get('models') === '1') setTimeout(openModels, 400);

  /* soft floating particles behind the chat */
  (function background() {
    const cv = document.getElementById('bg');
    if (!cv) return;
    const cx = cv.getContext('2d');
    let W = 0, H = 0, ps = [];
    const resize = () => { W = cv.width = innerWidth; H = cv.height = innerHeight; };
    const init = () => {
      ps = Array.from({ length: 60 }, () => ({
        x: Math.random() * W, y: Math.random() * H,
        r: 2.0 + Math.random() * 6.5,
        vx: (Math.random() - .5) * .14, vy: .05 + Math.random() * .18,
        a: .10 + Math.random() * .22,
        h: Math.random() < .70 ? 212 : (Math.random() < .65 ? 190 : 36)
      }));
    };
    const tick = () => {
      cx.clearRect(0, 0, W, H);
      for (const p of ps) {
        p.x += p.vx; p.y += p.vy;
        if (p.y > H + 30) { p.y = -30; p.x = Math.random() * W; }
        if (p.x > W + 30) p.x = -30;
        if (p.x < -30) p.x = W + 30;
        const r = p.r * 2.4;
        const g = cx.createRadialGradient(p.x, p.y, 0, p.x, p.y, r);
        g.addColorStop(0, `hsla(${p.h},90%,62%,${p.a})`);
        g.addColorStop(1, 'hsla(0,0%,100%,0)');
        cx.fillStyle = g;
        cx.beginPath(); cx.arc(p.x, p.y, r, 0, 6.2832); cx.fill();
      }
      requestAnimationFrame(tick);
    };
    resize(); init(); tick();
    addEventListener('resize', () => { resize(); init(); });
  })();
})();

</script>
</body>
</html>






)HTML";

} // namespace aul
