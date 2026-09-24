"""Build a self-contained replay of preselected, independently verified evidence.

No experiment is run and no showcase is selected by outcome. The nine recorded
missions are geometry h00, measured timing, three methods and three scenarios.
The HTML works directly from disk without a server, library, font or network call.
"""

# ruff: noqa: E501 -- The self-contained HTML/CSS/JS template is embedded verbatim.

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
from pathlib import Path
from typing import Any

METHODS = ("fixed_route", "native_adaptive", "native_recovery")
SCENARIOS = ("nominal", "early_hold", "late_hold")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compact(raw: dict[str, Any], sha: str) -> dict[str, Any]:
    profile = raw["profile"]
    initial = {
        "tick": 0,
        "positions": raw.get("initial_positions", profile["initial_positions"]),
        "headings": raw.get("initial_headings", profile["initial_headings"]),
        "reason": "initial",
    }
    frames = [initial] + [
        {
            "tick": m["tick"],
            "positions": m["predicted_positions"],
            "headings": m["predicted_headings"],
            "reason": m["reason"],
        }
        for m in raw.get("motion", [])
    ]
    decisions = []
    for event in raw.get("decisions", []):
        forecast = event["plan"].get("active_forecast")
        decisions.append(
            {
                key: event.get(key)
                for key in (
                    "requested_tick",
                    "delivered_tick",
                    "outcome",
                    "compute_s",
                    "charged_delay_s",
                    "activation_tick",
                    "expires_tick",
                )
            }
            | {
                "warning": event["plan"].get("warning"),
                "margin": forecast["target_margin"] if forecast else None,
            }
        )
    return {
        "status": raw["status"],
        "frames": frames,
        "beliefs": [
            {key: b[key] for key in ("tick", "mean_variance", "observation_count")}
            for b in raw.get("beliefs", [])
        ],
        "decisions": decisions,
        "summary": raw["summary"],
        "raw_sha256": sha,
    }


def evidence(protocol_path: Path, run: Path, verification_path: Path) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    results_path = run / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    protocol_hash, results_hash = digest(protocol_path), digest(results_path)
    if protocol_hash != protocol_path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Protocol hash mismatch")
    if not verification.get("passed") or not results.get("source_unchanged"):
        raise ValueError("Replay requires a passed independent audit and stable execution sources")
    if (
        any(record.get("protocol_sha256") != protocol_hash for record in (results, verification))
        or verification.get("results_sha256") != results_hash
    ):
        raise ValueError("Verification, results and protocol refer to different evidence")
    profiles = [p for p in protocol["profiles"] if p["case_id"] == "h00"]
    if len(profiles) != 1:
        raise ValueError("The preselected geometry h00 is missing or duplicated")
    profile = profiles[0]
    rows = results["rows"]
    audited = {r["id"]: r for r in verification["audited_executions"]}
    records: dict[str, Any] = {}
    for scenario in SCENARIOS:
        records[scenario] = {}
        for method in METHODS:
            identifier = f"measured--h00--{scenario}--{method}"
            matching = [r for r in rows if r["id"] == identifier]
            if len(matching) != 1 or not audited.get(identifier, {}).get("passed"):
                raise ValueError(f"Missing, duplicated or unverified showcase: {identifier}")
            row = matching[0]
            path = (run / row["raw"]).resolve()
            if not path.is_relative_to(run.resolve()) or digest(path) != row["sha256"]:
                raise ValueError(f"Raw evidence changed or escapes run directory: {identifier}")
            if audited[identifier]["raw_sha256"] != row["sha256"]:
                raise ValueError(f"Raw evidence differs from independent audit: {identifier}")
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                raw = json.load(stream)
            if raw["summary"] != row["summary"] or raw["status"] != row["status"]:
                raise ValueError(f"Raw summary differs from manifest: {identifier}")
            records[scenario][method] = _compact(raw, row["sha256"])
    return {
        "case_id": "h00",
        "schedule": "measured",
        "target": profile["target"],
        "dt": profile["gate"]["dt"],
        "deadline_ticks": profile["deadline_ticks"],
        "pool_bounds": profile["pool_bounds"],
        "center_bounds": profile["gate"]["bounds"],
        "scenarios": {name: protocol["scenarios"][name] for name in SCENARIOS},
        "methods": METHODS,
        "records": records,
        "provenance": {
            "protocol_sha256": protocol_hash,
            "results_sha256": results_hash,
            "verification_sha256": digest(verification_path),
        },
    }


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FIELDWORK · Native mission replay</title>
<style>
:root{color-scheme:light;--ink:#102838;--muted:#5b6f7a;--line:#d5e0e5;--paper:#f2f5f5;--blue:#1674b6;--teal:#087e76;--orange:#ca6028}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:1500px;margin:auto;padding:36px 30px 24px}header{display:flex;justify-content:space-between;gap:24px;align-items:flex-start}
.eyebrow{font-size:11px;font-weight:800;letter-spacing:.18em;color:var(--teal);text-transform:uppercase}h1{font-size:clamp(26px,3vw,40px);line-height:1.1;margin:8px 0 10px;letter-spacing:-.035em}p{margin:0}.intro{max-width:810px;color:var(--muted)}.mark{white-space:nowrap;font-size:12px;border:1px solid var(--line);padding:8px 12px;border-radius:24px;background:white}
.notice{margin:22px 0 20px;padding:12px 16px;background:#e8efef;border-left:3px solid var(--teal);font-size:13px;color:#314b55}.notice a{color:#075f64;font-weight:700}.toolbar{display:flex;align-items:end;gap:16px;flex-wrap:wrap;margin-bottom:16px}.control{display:grid;gap:5px}.label,label{font-size:11px;font-weight:750;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}select,button{font:inherit;border:1px solid #b6c9cf;background:white;color:var(--ink);border-radius:8px;padding:9px 12px;min-height:42px}button{cursor:pointer}button:hover{border-color:var(--teal);background:#e7f1ef}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #77b6ef;outline-offset:3px}#play{background:var(--ink);color:white;min-width:94px}.clock{margin-left:auto;text-align:right;min-width:155px}.clock strong{font-size:28px;font-variant-numeric:tabular-nums;font-weight:650;line-height:1}.clock small{display:block;color:var(--muted);margin-top:5px}.timeline{display:flex;align-items:center;gap:16px;background:white;border:1px solid var(--line);border-radius:12px;padding:12px 16px}.timeline input{width:100%;accent-color:var(--teal);cursor:pointer}.timeline span{font-size:12px;color:var(--muted);white-space:nowrap}.scenario-note{font-size:13px;color:var(--muted);min-height:24px;margin:8px 2px 15px}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.card{background:white;border:1px solid var(--line);border-radius:14px;overflow:hidden}.card-head{padding:18px 18px 14px;border-bottom:1px solid #e5ecef}.card-head h2{font-size:18px;line-height:1.3;margin:0 0 5px;letter-spacing:-.015em}.description{font-size:12px;color:var(--muted);min-height:36px}.topline{display:flex;justify-content:space-between;align-items:center;gap:8px;min-height:48px}.status{font-size:10px;font-weight:750;text-transform:uppercase;letter-spacing:.04em;border-radius:4px;background:#eef3f5;padding:4px 7px;white-space:nowrap}.status.warn{background:#fff0de;color:#95520d}.status.good{background:#e2f2eb;color:#216048}.route{display:block;width:100%;height:auto;aspect-ratio:440/228;background:#fafdfd}.readout{padding:12px 18px 0;display:grid;grid-template-columns:1fr 1fr;gap:12px}.number{font-size:24px;line-height:1.2;font-variant-numeric:tabular-nums;letter-spacing:-.03em;margin:3px 0}.number small{font-size:13px;color:var(--muted)}.subtle{font-size:11px;color:var(--muted)}.chart{width:100%;display:block;aspect-ratio:440/160;margin-top:4px}.events{margin:0 18px;padding:12px 0;display:grid;gap:6px;border-top:1px solid #e5ecef;font-size:12px;min-height:88px}.event-row{display:flex;justify-content:space-between;gap:10px}.event-row span:first-child{color:var(--muted)}.event-row strong{font-weight:650;text-align:right;font-variant-numeric:tabular-nums}.final{padding:12px 18px;background:#f5f8f8;border-top:1px solid var(--line);display:flex;justify-content:space-between;gap:12px;font-size:12px}.final strong{font-variant-numeric:tabular-nums}.legend{display:flex;flex-wrap:wrap;gap:20px;margin:17px 0 12px;color:var(--muted);font-size:12px}.legend span{display:flex;align-items:center;gap:7px}.swatch{width:24px;height:3px;display:inline-block;background:var(--blue)}.swatch.robot2{background:var(--orange)}.swatch.bounds{background:none;border-top:2px dashed #93aab3}.swatch.target{background:none;border-top:2px dashed #a53b53}.explain{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;border-top:1px solid var(--line);padding-top:17px;margin-top:8px;font-size:12px;color:var(--muted)}.explain strong{display:block;color:var(--ink);font-size:13px;margin-bottom:5px}.foot{display:flex;justify-content:space-between;gap:20px;color:var(--muted);font-size:11px;margin-top:22px}details{border-top:1px solid var(--line);margin-top:18px;padding-top:12px;color:var(--muted);font-size:11px}summary{cursor:pointer;font-weight:650}pre{font-size:10px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.7;background:#e8eeee;padding:12px;border-radius:8px}.chart text,.route text{font-family:"Segoe UI",system-ui,sans-serif}.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)}
@media(max-width:980px){main{padding:24px 18px}.cards{grid-template-columns:1fr}.card{max-width:700px;width:100%;margin:auto}.description{min-height:0}.route{max-height:270px}.chart{max-height:180px}.explain{grid-template-columns:1fr;gap:12px}.mark{display:none}.clock{margin-left:0}.toolbar{gap:10px}.foot{display:block}}@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
</style></head><body><main>
<header><div><div class="eyebrow">FIELDWORK / recorded evidence</div><h1>What happens before the deadline?</h1><p class="intro">Replay two robots mapping the same pool under three planning methods. The original mission clock keeps running while each planner computes its next decision.</p></div><div class="mark">Recorded pool simulation · works offline</div></header>
<div class="notice"><strong>One preselected start configuration, not a statistical result.</strong> This replay shows case h00, including the time spent planning. __REPORT_LINK__</div>
<div class="toolbar"><div class="control"><label for="scenario">Mission condition</label><select id="scenario"><option value="nominal">Nominal execution</option><option value="early_hold">Early motion pause</option><option value="late_hold">Late motion pause</option></select></div><button id="play" type="button" aria-label="Play recorded mission">▶ Play</button><button id="reset" type="button">↺ Reset</button><div class="control"><label for="speed">Replay speed</label><select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></div><div class="clock"><strong id="clock">0.0 / 20.0 s</strong><small>Original mission time</small></div></div>
<div class="timeline"><span>Start</span><label for="time" class="sr-only">Mission time in control ticks</label><input id="time" type="range" min="0" max="200" step="1" value="0"><span>Deadline</span></div><p id="scenario-note" class="scenario-note"></p>
<section id="cards" class="cards" aria-label="Recorded method comparison"></section>
<div class="legend"><span><i class="swatch"></i>Robot 1</span><span><i class="swatch robot2"></i>Robot 2</span><span><i class="swatch bounds"></i>Robot-center limits</span><span><i class="swatch target"></i>Fixed uncertainty target</span><span>Dots = received sample locations</span></div>
<div class="explain"><div><strong>Read the path</strong>Solid trails and robot headings come from recorded execution. A boundary or separation hold stops both robots under this ideal model. Robot symbols are drawn larger for visibility.</div><div><strong>Read the uncertainty</strong>The Gaussian process (GP) curve changes only when measurements arrive. Its variance measures model uncertainty. Actual map RMSE measures error against the known simulated field; lower is better. The uncertainty target is fixed before these missions.</div><div><strong>Read the warning</strong>The recovery method predicts what happens if its current routes stay unchanged. The number in parentheses is the target minus predicted uncertainty: below zero means a predicted miss. This forecast does not include the adaptive planner’s future replanning.</div></div>
<details><summary>Evidence and replay provenance</summary><p>All displayed states are read from independently audited raw records. This page performs no simulation or new GP estimation. Results for an incomplete execution stop at its last recorded state.</p><pre id="provenance"></pre></details>
<div class="foot"><span>Same time and sensing limits · Matched sensor noise · Ideal vehicle models</span><span>Use the full study report for paired comparisons and uncertainty intervals.</span></div>
</main><script id="replay-data" type="application/json">__EVIDENCE__</script><script>
"use strict";
const D=JSON.parse(document.getElementById("replay-data").textContent);
const meta={fixed_route:["Fixed routes","Follows the initial lines throughout the mission."],native_adaptive:["Ordinary adaptation","Replans from received measurements for the next sampling time."],native_recovery:["Warning-triggered recovery","May change a route when unchanged routes are predicted to miss the target."]};
const colors=["#1674b6","#ca6028"],NS="http://www.w3.org/2000/svg";
let tick=0,playing=false,lastStamp=null,accumulator=0,scenario="nominal";
const slider=document.getElementById("time"), play=document.getElementById("play"), panels={};
slider.max=String(D.deadline_ticks);
const fmt=(value,n=4)=>typeof value==="number"&&Number.isFinite(value)?value.toFixed(n):"—";
const lastAt=(values,at)=>{let found=null;for(const value of values){if(value.tick>at)break;found=value;}return found;};
function svgNode(tag,attributes={},text=null){const node=document.createElementNS(NS,tag);for(const [key,value] of Object.entries(attributes))node.setAttribute(key,String(value));if(text!==null)node.textContent=text;return node;}
function line(svg,x1,y1,x2,y2,stroke,width=1,dash=null){const attrs={x1,y1,x2,y2,stroke,"stroke-width":width};if(dash)attrs["stroke-dasharray"]=dash;svg.append(svgNode("line",attrs));}
for(const method of D.methods){const card=document.createElement("article");card.className="card";card.innerHTML=`<div class="card-head"><div class="topline"><h2>${meta[method][0]}</h2><span class="status">Ready</span></div><p class="description">${meta[method][1]}</p></div><svg class="route" viewBox="0 0 440 228" role="img" aria-label="Recorded robot paths in the pool"></svg><div class="readout"><div><div class="label">Model uncertainty</div><div class="number variance">—</div><div class="subtle target"></div></div><div><div class="label">Received samples</div><div class="number receipts">0</div><div class="subtle">Both robots combined</div></div></div><svg class="chart" viewBox="0 0 440 160" role="img" aria-label="Received GP uncertainty over mission time"></svg><div class="events"><div class="event-row"><span>Planning</span><strong class="planning">—</strong></div><div class="event-row"><span>Activated route changes</span><strong class="changes">0</strong></div><div class="event-row"><span>Static-route forecast</span><strong class="warning">—</strong></div></div><div class="final"><span class="final-state">Final outcome at deadline</span><span>Actual map RMSE <strong class="rmse">—</strong></span></div>`;document.getElementById("cards").append(card);panels[method]=card;card.querySelector(".target").textContent="Mean GP variance; target ≤ "+fmt(D.target);}
function routePlot(svg,record,frame,at){svg.replaceChildren();const [xmin,xmax,ymin,ymax]=D.pool_bounds;const scale=Math.min(378/(xmax-xmin),160/(ymax-ymin));const ox=31+(378-scale*(xmax-xmin))/2,oy=30+(160-scale*(ymax-ymin))/2;const X=x=>ox+(x-xmin)*scale,Y=y=>oy+(ymax-y)*scale;svg.append(svgNode("rect",{x:X(xmin),y:Y(ymax),width:(xmax-xmin)*scale,height:(ymax-ymin)*scale,rx:3,fill:"#eaf5f5",stroke:"#9dbbc1"}));for(let x=Math.ceil(xmin);x<=xmax;x++){line(svg,X(x),Y(ymin),X(x),Y(ymax),"#d6e6e8");svg.append(svgNode("text",{x:X(x),y:Y(ymin)+18,"text-anchor":"middle",fill:"#6b838d","font-size":10},String(x)));}for(const y of [ymin,ymax])svg.append(svgNode("text",{x:X(xmin)-8,y:Y(y)+3,"text-anchor":"end",fill:"#6b838d","font-size":10},fmt(y,1)));const [cx0,cx1,cy0,cy1]=D.center_bounds;svg.append(svgNode("rect",{x:X(cx0),y:Y(cy1),width:(cx1-cx0)*scale,height:(cy1-cy0)*scale,fill:"none",stroke:"#93aab3","stroke-dasharray":"5 4"}));svg.append(svgNode("text",{x:408,y:218,"text-anchor":"end",fill:"#6b838d","font-size":10},"Position (m)"));const trace=record.frames.filter(f=>f.tick<=at);for(let robot=0;robot<2;robot++){svg.append(svgNode("polyline",{points:trace.map(f=>`${X(f.positions[robot][0])},${Y(f.positions[robot][1])}`).join(" "),fill:"none",stroke:colors[robot],"stroke-width":2.5,"stroke-linejoin":"round"}));for(const belief of record.beliefs.filter(b=>b.tick<=at)){const site=lastAt(record.frames,belief.tick);if(site)svg.append(svgNode("circle",{cx:X(site.positions[robot][0]),cy:Y(site.positions[robot][1]),r:3,fill:"white",stroke:colors[robot],"stroke-width":1.5}));}if(frame){const [x,y]=frame.positions[robot],angle=-frame.headings[robot]*180/Math.PI;svg.append(svgNode("polygon",{points:"10,0 -6,-5 -3,0 -6,5",fill:colors[robot],stroke:"white","stroke-width":1.2,transform:`translate(${X(x)} ${Y(y)}) rotate(${angle})`}));svg.append(svgNode("text",{x:X(x),y:Y(y)-13,"text-anchor":"middle",fill:colors[robot],"font-size":10,"font-weight":700},String(robot+1)));}}}
function chartPlot(svg,record,at){svg.replaceChildren();const x0=44,x1=419,y0=12,y1=120;const X=t=>x0+t/D.deadline_ticks*(x1-x0),Y=v=>y1-v*(y1-y0);const hold=D.scenarios[scenario];if(hold.length)svg.append(svgNode("rect",{x:X(Math.min(...hold)-1),y:y0,width:X(Math.max(...hold))-X(Math.min(...hold)-1),height:y1-y0,fill:"#f4eadb"}));for(const value of [0,0.5,1]){line(svg,x0,Y(value),x1,Y(value),"#e3eaed");svg.append(svgNode("text",{x:x0-8,y:Y(value)+3,"text-anchor":"end",fill:"#6b838d","font-size":10},fmt(value,1)));}for(const t of [0,D.deadline_ticks/2,D.deadline_ticks]){svg.append(svgNode("text",{x:X(t),y:142,"text-anchor":"middle",fill:"#6b838d","font-size":10},fmt(t*D.dt,0)+" s"));}line(svg,x0,Y(D.target),x1,Y(D.target),"#a53b53",1.5,"5 4");const data=record.beliefs.filter(b=>b.tick<=at);if(data.length){let path=`M${X(data[0].tick)} ${Y(data[0].mean_variance)}`;for(let i=1;i<data.length;i++)path+=` H${X(data[i].tick)} V${Y(data[i].mean_variance)}`;path+=` H${X(Math.min(at,record.frames.at(-1).tick))}`;svg.append(svgNode("path",{d:path,fill:"none",stroke:"#087e76","stroke-width":2.5}));const b=data.at(-1);svg.append(svgNode("circle",{cx:X(Math.min(at,record.frames.at(-1).tick)),cy:Y(b.mean_variance),r:3,fill:"#087e76"}));}line(svg,X(at),y0,X(at),y1,"#869eaa",1,"2 3");}
function render(){slider.value=String(tick);document.getElementById("clock").textContent=`${fmt(tick*D.dt,1)} / ${fmt(D.deadline_ticks*D.dt,1)} s`;const hold=D.scenarios[scenario];document.getElementById("scenario-note").textContent=hold.length?`Externally imposed motion pause from ${fmt((Math.min(...hold)-1)*D.dt,1)} to ${fmt(Math.max(...hold)*D.dt,1)} s. Sampling and the original deadline continue.`:"No external motion pause. Boundary and separation limits still apply.";for(const method of D.methods){const card=panels[method],r=D.records[scenario][method],end=r.frames.at(-1).tick,at=Math.min(tick,end),frame=lastAt(r.frames,at),belief=lastAt(r.beliefs,at);routePlot(card.querySelector(".route"),r,frame,at);chartPlot(card.querySelector(".chart"),r,at);card.querySelector(".variance").textContent=belief?fmt(belief.mean_variance):"—";card.querySelector(".receipts").textContent=belief?String(belief.observation_count):"—";const pending=r.decisions.find(d=>d.requested_tick<=at&&(d.delivered_tick===null||d.delivered_tick>at)&&at<D.deadline_ticks);const delivered=r.decisions.filter(d=>d.delivered_tick!==null&&d.delivered_tick<=at);const latest=delivered.at(-1);const freshForecast=latest&&["activated","retained","target_predicted_met","monitor_only"].includes(latest.outcome);const activated=delivered.filter(d=>d.outcome==="activated").length;card.querySelector(".planning").textContent=method==="fixed_route"?"No replanning":pending?`Pending since ${fmt(pending.requested_tick*D.dt,1)} s`:latest?(latest.outcome==="expired"?"Late plan rejected":latest.outcome==="over_budget"?"Over-budget plan rejected":"Decision delivered"):"Waiting";card.querySelector(".changes").textContent=String(activated);card.querySelector(".warning").textContent=freshForecast&&latest.warning!==null?`${latest.warning?"Predicted miss":"Predicted target met"} (${fmt(latest.margin,3)})`:"Not available";const badge=card.querySelector(".status");badge.className="status";if(r.status!=="completed"&&tick>=end){badge.textContent="Execution failed";badge.classList.add("warn");}else if(tick===D.deadline_ticks){badge.textContent=r.summary.target_met?"Target met":"Target missed";badge.classList.add(r.summary.target_met?"good":"warn");}else if(pending){badge.textContent="Planning";}else if(frame&&frame.reason.endsWith("hold")){badge.textContent=frame.reason==="explicit_hold"?"Motion pause":frame.reason==="boundary_hold"?"Boundary hold":"Separation hold";badge.classList.add("warn");}else badge.textContent=tick===0?"Ready":"Moving";const finalVisible=tick>=end;card.querySelector(".rmse").textContent=finalVisible?fmt(r.summary.map_rmse):"at finish";card.querySelector(".final-state").textContent=!finalVisible?"Final metrics appear at finish":r.status!=="completed"?`Failed at ${fmt(end*D.dt,1)} s`:r.summary.target_met?"Fixed target met":"Fixed target missed";}}
function setPlaying(value){playing=value;lastStamp=null;play.textContent=value?"Ⅱ Pause":"▶ Play";play.setAttribute("aria-label",value?"Pause recorded mission":"Play recorded mission");}
play.addEventListener("click",()=>{if(tick>=D.deadline_ticks){tick=0;accumulator=0;render();}setPlaying(!playing);});document.getElementById("reset").addEventListener("click",()=>{setPlaying(false);tick=0;accumulator=0;render();});slider.addEventListener("input",()=>{setPlaying(false);tick=Number(slider.value);accumulator=0;render();});document.getElementById("scenario").addEventListener("change",event=>{scenario=event.target.value;setPlaying(false);tick=0;accumulator=0;render();});
function animation(stamp){if(playing){if(lastStamp!==null){accumulator+=(stamp-lastStamp)/1000*Number(document.getElementById("speed").value);const steps=Math.floor(accumulator/D.dt);if(steps){accumulator-=steps*D.dt;tick=Math.min(D.deadline_ticks,tick+steps);render();if(tick===D.deadline_ticks)setPlaying(false);}}lastStamp=stamp;}requestAnimationFrame(animation);}document.getElementById("provenance").textContent=JSON.stringify({selection:"Preselected h00; measured timing; three scenarios and three methods",...D.provenance,raw_sha256:Object.fromEntries(Object.entries(D.records).map(([key,arms])=>[key,Object.fromEntries(Object.entries(arms).map(([method,r])=>[method,r.raw_sha256]))]))},null,2);render();requestAnimationFrame(animation);
</script></body></html>"""


def build(protocol: Path, run: Path, verification: Path, out: Path, report_url: str) -> None:
    if report_url.lower().startswith(("javascript:", "data:")):
        raise ValueError("Report link must be a document path or normal web URL")
    data = evidence(protocol, run, verification)
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    report = (
        f'<a href="{html.escape(report_url, quote=True)}">Read the full study report →</a>'
        if report_url
        else "Read the accompanying study report for paired results and their limitations."
    )
    rendered = HTML.replace("__EVIDENCE__", encoded).replace("__REPORT_LINK__", report)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(rendered)
    print(json.dumps({"output": str(out), "bytes": out.stat().st_size, "showcase_missions": 9}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report-url", default="")
    args = parser.parse_args()
    build(
        args.protocol.resolve(),
        args.run.resolve(),
        args.verification.resolve(),
        args.out.resolve(),
        args.report_url,
    )


if __name__ == "__main__":
    main()
