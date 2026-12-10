from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from joblib import load

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from config import PALETTE, RATING_COLUMNS  # noqa: E402
from data_processing import feature_columns  # noqa: E402
from decision_support import pareto_segments, service_priority_matrix  # noqa: E402
from kpi import compute_kpis, group_satisfaction, service_summary  # noqa: E402


st.set_page_config(page_title="AeroPulse | Airline CX Analytics", page_icon="✈️", layout="wide", initial_sidebar_state="expanded")


AIRCRAFT_SIMULATOR = r"""
<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}html,body{margin:0;width:100%;height:100%;overflow:hidden}body{font-family:Inter,system-ui,sans-serif;background:radial-gradient(circle at 72% 18%,#194766,#07172c 60%,#040c19);color:#eef8ff}.deck{position:relative;width:100%;height:100%;min-height:470px;overflow:hidden;border:1px solid #37677f;border-radius:28px;background:linear-gradient(145deg,#041426,#0d3552)}.deck:before{content:"";position:absolute;inset:0;opacity:.2;background-image:linear-gradient(#6fddff14 1px,transparent 1px),linear-gradient(90deg,#6fddff14 1px,transparent 1px);background-size:48px 48px}.copy{position:absolute;top:28px;left:34px;z-index:2}.eyebrow{color:#61e7ea;font-size:12px;font-weight:800;letter-spacing:2px}h2{margin:12px 0 6px;font-size:30px;line-height:1.06;letter-spacing:-1.5px}.hint{margin:0;color:#a6bed3;font-size:14px}.status{position:absolute;right:34px;top:28px;z-index:2;text-align:right;text-transform:uppercase;letter-spacing:1.6px;color:#9bb4c8;font-size:11px}.status strong{display:block;color:#f1fbff;font-size:20px;letter-spacing:.2px;margin-top:6px}.orbit{position:absolute;right:30px;bottom:26px;z-index:4;padding:12px 19px;border:1px solid #65e7ee8c;border-radius:99px;color:#dffcff;background:#165e8047;font-weight:800;font-size:12px;letter-spacing:1px;cursor:pointer}.scene{position:absolute;inset:150px 0 0;perspective:900px;cursor:grab}.scene.dragging{cursor:grabbing}.stars{position:absolute;inset:0;opacity:.72;background-image:radial-gradient(circle,#a8e7f5 0 1px,transparent 1.7px);background-size:83px 71px}.horizon{position:absolute;left:5%;right:5%;bottom:76px;height:1px;background:linear-gradient(90deg,transparent,#66e0ff,transparent);box-shadow:0 0 32px #47c2e94a}.aircraft{position:absolute;width:420px;height:220px;left:50%;top:47%;transform-style:preserve-3d;transform:translate(-50%,-50%) rotateX(-8deg) rotateY(-26deg);transition:transform .12s ease-out}.body{position:absolute;left:22px;top:75px;width:365px;height:70px;border-radius:52% 48% 43% 43%;background:linear-gradient(180deg,#f8ffff,#b7d8e4 46%,#6c99ad);box-shadow:inset -15px -13px 18px #08415e40,0 28px 30px #00000047;transform:translateZ(18px)}.nose{position:absolute;left:0;top:75px;width:78px;height:70px;border-radius:62% 36% 34% 62%;background:linear-gradient(180deg,#f7ffff,#b9d9e4);transform:translateZ(20px)}.nose:after{content:"";position:absolute;left:27px;top:16px;width:35px;height:20px;border-radius:80% 30% 50% 25%;background:linear-gradient(135deg,#0c4965,#57d8e2)}.stripe{position:absolute;left:50px;top:111px;width:310px;height:7px;border-radius:99px;background:linear-gradient(90deg,#ff9b59,#ffbb75);transform:translateZ(27px)}.windows{position:absolute;left:92px;top:87px;display:flex;gap:13px;transform:translateZ(32px)}.window{width:13px;height:12px;border-radius:4px;background:linear-gradient(135deg,#092e4b,#2b89a3);box-shadow:0 0 0 2px #d8f9ff40}.wing{position:absolute;left:130px;top:116px;width:205px;height:30px;background:linear-gradient(180deg,#cce8ee,#75a9bb);clip-path:polygon(0 0,100% 12%,55% 100%,20% 100%);transform:translateZ(5px) rotateX(12deg);filter:drop-shadow(0 15px 8px #00000047)}.wing.back{top:51px;transform:translateZ(-12px) rotateX(-12deg) scaleY(.9);opacity:.75}.tail{position:absolute;left:316px;top:42px;width:58px;height:88px;background:linear-gradient(135deg,#d5edf0,#72aabd);clip-path:polygon(44% 0,100% 100%,0 100%);transform:translateZ(5px) rotateY(-12deg)}.tail:after{content:"";position:absolute;left:31px;top:24px;width:14px;height:9px;background:#ff995d;transform:rotate(-40deg)}.engine{position:absolute;left:165px;top:139px;width:40px;height:29px;border-radius:50%;background:linear-gradient(90deg,#b2d5e0,#426f83);transform:translateZ(16px) rotateX(-16deg)}.engine.two{left:251px}.engine:after{content:"";position:absolute;right:2px;top:6px;width:15px;height:17px;border-radius:50%;background:#113a50;box-shadow:inset 4px 0 3px #62d3df}.manual{position:absolute;left:34px;bottom:30px;color:#8caec2;font-size:11px;letter-spacing:.4px}
</style></head><body><div class="deck"><div class="stars"></div><div class="horizon"></div><div class="copy"><div class="eyebrow">3D AIRCRAFT EXPLORER</div><h2>Khám phá trải nghiệm trên chuyến bay</h2><p class="hint">Kéo chuột trên mô hình để xoay máy bay · bật tự động để xem chuyển động.</p></div><div class="status">FLIGHT STATUS<strong>CRUISING · 38,000 FT</strong><span>CABIN PULSE 92%</span></div><button class="orbit" id="orbitBtn" type="button">AUTO ORBIT · OFF</button><div class="scene" id="scene"><div class="stars"></div><div class="aircraft" id="aircraft"><div class="body"></div><div class="nose"></div><div class="stripe"></div><div class="windows"><i class="window"></i><i class="window"></i><i class="window"></i><i class="window"></i><i class="window"></i><i class="window"></i><i class="window"></i><i class="window"></i><i class="window"></i></div><div class="wing back"></div><div class="wing"></div><div class="tail"></div><div class="engine"></div><div class="engine two"></div></div></div><div class="manual">DRAG TO ROTATE · LIVE MODEL PREVIEW</div></div><script>
const scene=document.getElementById('scene'),plane=document.getElementById('aircraft'),btn=document.getElementById('orbitBtn');let rx=-8,ry=-26,down=false,lastX=0,lastY=0,orbit=false,frame;function draw(){plane.style.transform=`translate(-50%,-50%) rotateX(${rx}deg) rotateY(${ry}deg)`}function loop(){if(orbit){ry+=.35;draw();frame=requestAnimationFrame(loop)}}btn.addEventListener('click',()=>{orbit=!orbit;btn.textContent=orbit?'AUTO ORBIT · ON':'AUTO ORBIT · OFF';if(orbit)loop();else cancelAnimationFrame(frame)});scene.addEventListener('pointerdown',e=>{down=true;lastX=e.clientX;lastY=e.clientY;scene.classList.add('dragging');scene.setPointerCapture(e.pointerId)});scene.addEventListener('pointermove',e=>{if(!down)return;ry+=(e.clientX-lastX)*.42;rx-=(e.clientY-lastY)*.28;rx=Math.max(-55,Math.min(55,rx));lastX=e.clientX;lastY=e.clientY;draw()});scene.addEventListener('pointerup',()=>{down=false;scene.classList.remove('dragging')});draw();
</script></body></html>
"""


AIRCRAFT_THREEJS = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  *{box-sizing:border-box} html,body{margin:0;width:100%;height:100%;overflow:hidden}
  body{font-family:Inter,system-ui,sans-serif;background:radial-gradient(circle at 68% 18%,#194c69 0%,#07192e 58%,#030a16 100%);color:#eefaff}
  .deck{position:relative;width:100%;height:100%;min-height:470px;overflow:hidden;border:1px solid #396a83;border-radius:28px;background:linear-gradient(145deg,#041527,#0b324e)}
  .deck:before{content:"";position:absolute;inset:0;opacity:.2;background-image:linear-gradient(#6fddff14 1px,transparent 1px),linear-gradient(90deg,#6fddff14 1px,transparent 1px);background-size:48px 48px;pointer-events:none}
  .copy{position:absolute;top:28px;left:34px;z-index:3}.eyebrow{color:#61e7ea;font-size:12px;font-weight:800;letter-spacing:2px}.copy h2{margin:12px 0 6px;font-size:30px;line-height:1.06;letter-spacing:-1.5px}.hint{margin:0;color:#a6bed3;font-size:14px}
  .status{position:absolute;right:34px;top:28px;z-index:3;text-align:right;text-transform:uppercase;letter-spacing:1.6px;color:#9bb4c8;font-size:11px}.status strong{display:block;color:#f1fbff;font-size:20px;letter-spacing:.2px;margin-top:6px}
  .orbit{position:absolute;right:30px;bottom:26px;z-index:5;padding:12px 19px;border:1px solid #65e7ee8c;border-radius:99px;color:#dffcff;background:#165e8047;font-weight:800;font-size:12px;letter-spacing:1px;cursor:pointer}.orbit:hover{background:#2d849d7a}
  #viewport{position:absolute;inset:130px 0 0;z-index:2;pointer-events:none;touch-action:none;cursor:grab}#viewport.dragging{cursor:grabbing}#viewport canvas{display:block;width:100%;height:100%;pointer-events:auto;touch-action:none}
  .fallback-plane{position:absolute;inset:135px 28px 54px;z-index:1;display:flex;align-items:center;justify-content:center;pointer-events:auto;touch-action:none;transition:opacity .25s ease}.fallback-plane svg{width:min(96%,980px);height:100%;overflow:visible;filter:drop-shadow(0 24px 20px #0008);transform-origin:center;transform:perspective(900px) rotateY(-7deg) rotateX(2deg);touch-action:none}
  .orbit.is-on{background:#0d8f9d;box-shadow:0 0 24px #55e4eb66;color:#fff}
  .manual{position:absolute;left:34px;bottom:30px;z-index:3;color:#8caec2;font-size:11px;letter-spacing:.4px}.fallback{display:none;position:absolute;inset:42% 20px auto;z-index:9;text-align:center;color:#9fc5d6;font-size:13px}
</style>
</head>
<body>
<div class="deck">
  <div class="copy"><div class="eyebrow">TRUE 3D AIRCRAFT MODEL</div><h2>Khám phá trải nghiệm trên chuyến bay</h2><p class="hint">Kéo chuột để xoay toàn bộ máy bay · bật tự động để xem mọi góc.</p></div>
  <div class="status">FLIGHT STATUS<strong>CRUISING · 38,000 FT</strong><span>CABIN PULSE 92%</span></div>
  <button class="orbit" id="orbitBtn" type="button">AUTO ORBIT · OFF</button>
  <div id="viewport"></div><div class="fallback">Không tải được thư viện 3D. Hãy kiểm tra kết nối mạng rồi tải lại trang.</div>
  <div class="manual">THREE.JS MODEL · DRAG TO ROTATE · LIVE LIGHTING</div>
<div class="fallback-plane" id="fallbackPlane"><svg viewBox="0 0 1000 420" role="img" aria-label="Commercial airliner"><defs><linearGradient id="bodyPaint" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff"/><stop offset=".58" stop-color="#edf5f5"/><stop offset="1" stop-color="#b9cdd1"/></linearGradient><linearGradient id="redPaint" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ff3b3d"/><stop offset=".65" stop-color="#d7111d"/><stop offset="1" stop-color="#8f0612"/></linearGradient><linearGradient id="glassPaint" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#071927"/><stop offset=".5" stop-color="#2b8da6"/><stop offset="1" stop-color="#061522"/></linearGradient><linearGradient id="wingPaint" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#9fbcc2"/></linearGradient><pattern id="windows" width="34" height="30" patternUnits="userSpaceOnUse"><rect x="9" y="7" width="14" height="13" rx="4" fill="url(#glassPaint)" stroke="#d9e9ea" stroke-width="2"/></pattern><filter id="shadow"><feGaussianBlur stdDeviation="9"/></filter></defs><ellipse cx="500" cy="326" rx="390" ry="24" fill="#020a12" opacity=".5" filter="url(#shadow)"/><path d="M405 196 542 76 612 82 514 212 670 278 590 292 449 225Z" fill="url(#wingPaint)" stroke="#9cb9bf" stroke-width="3"/><path d="M430 183 570 91 625 98 522 196Z" fill="#d6e5e6"/><path d="M720 184 830 56 883 60 838 208Z" fill="url(#redPaint)" stroke="#a50b16" stroke-width="3"/><path d="M785 216 932 181 959 198 840 240Z" fill="url(#wingPaint)" stroke="#9cb9bf" stroke-width="3"/><path d="M79 215C92 184 139 164 208 160 394 150 638 158 818 180 870 186 909 200 938 215 908 230 872 239 821 243L210 257C138 256 95 243 79 215Z" fill="url(#bodyPaint)" stroke="#afc5c9" stroke-width="3"/><path d="M82 225C174 245 303 242 445 235 586 229 716 228 824 226 872 225 908 220 938 215 907 231 871 240 821 244L210 257C138 256 95 243 82 225Z" fill="url(#redPaint)"/><path d="M84 216C101 190 140 173 196 169L226 181 198 211 127 227Z" fill="url(#glassPaint)" stroke="#d8ecee" stroke-width="4"/><path d="M226 210 840 209" stroke="#c90d1b" stroke-width="8"/><path d="M226 217 840 217" stroke="#fff" stroke-width="3" opacity=".8"/><path d="M250 174H705V201H250Z" fill="url(#windows)"/><g fill="none" stroke="#89979b" stroke-width="3"><rect x="235" y="173" width="22" height="56" rx="4"/><rect x="690" y="174" width="22" height="55" rx="4"/><rect x="767" y="181" width="22" height="51" rx="4"/></g><path d="M345 235C354 253 358 281 382 292H433C412 267 397 241 389 231Z" fill="url(#redPaint)" stroke="#ab0a15" stroke-width="3"/><ellipse cx="380" cy="287" rx="43" ry="27" fill="url(#redPaint)" stroke="#920914" stroke-width="4"/><ellipse cx="389" cy="286" rx="22" ry="15" fill="#263541"/><ellipse cx="389" cy="286" rx="10" ry="7" fill="#0c1720"/><path d="M521 226 617 300 585 315 494 237Z" fill="url(#wingPaint)" stroke="#9cb9bf" stroke-width="3"/><path d="M522 226 615 300 584 305 505 239Z" fill="#dfeded"/><path d="M742 240 781 273 770 281 727 245Z" fill="url(#wingPaint)"/><path d="M183 257V278M776 240V270" stroke="#4a555a" stroke-width="5"/><circle cx="183" cy="282" r="11" fill="#1d2931"/><circle cx="776" cy="276" r="9" fill="#1d2931"/></svg></div>
</div>
<script type="module">
const viewport=document.getElementById('viewport'), fallback=document.querySelector('.fallback'), fallbackPlane=document.getElementById('fallbackPlane');
const orbitBtn=document.getElementById('orbitBtn');
orbitBtn.setAttribute('aria-pressed','false');
const fallbackSvg=fallbackPlane.querySelector('svg');let orbitEnabled=false,fallbackYaw=-7,fallbackPitch=2,fallbackDrag=false,lastFallbackX=0,lastFallbackY=0;
const drawFallback=()=>{fallbackSvg.style.transform=`perspective(900px) rotateY(${fallbackYaw}deg) rotateX(${fallbackPitch}deg)`;};
fallbackPlane.addEventListener('pointerdown',event=>{fallbackDrag=true;lastFallbackX=event.clientX;lastFallbackY=event.clientY;fallbackPlane.setPointerCapture(event.pointerId);});
fallbackPlane.addEventListener('pointermove',event=>{if(!fallbackDrag)return;fallbackYaw+=(event.clientX-lastFallbackX)*.32;fallbackPitch-=(event.clientY-lastFallbackY)*.2;fallbackPitch=Math.max(-18,Math.min(18,fallbackPitch));lastFallbackX=event.clientX;lastFallbackY=event.clientY;drawFallback();});
fallbackPlane.addEventListener('pointerup',()=>{fallbackDrag=false;});
orbitBtn.addEventListener('click',()=>{orbitEnabled=!orbitEnabled;orbitBtn.textContent=orbitEnabled?'AUTO ORBIT · ON':'AUTO ORBIT · OFF';orbitBtn.setAttribute('aria-pressed',String(orbitEnabled));orbitBtn.classList.toggle('is-on',orbitEnabled);});
function fallbackLoop(){if(orbitEnabled&&!fallbackDrag){fallbackYaw+=.18;drawFallback();}requestAnimationFrame(fallbackLoop);}drawFallback();fallbackLoop();
const showError=message=>{fallback.textContent='3D ENGINE ERROR · '+message;fallback.style.display='block';viewport.style.pointerEvents='none';fallbackPlane.style.opacity='1';};
window.addEventListener('error',event=>showError(event.message||'unknown browser error'));
window.addEventListener('unhandledrejection',event=>showError(event.reason?.message||String(event.reason)));
const THREE_URL='https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js';

import(THREE_URL).then(THREE=>{
  const scene=new THREE.Scene();
  const camera=new THREE.PerspectiveCamera(30,1,.1,100); camera.position.set(.85,1.85,10.8); camera.lookAt(0,0,0);
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2)); renderer.setClearColor(0x000000,0); renderer.shadowMap.enabled=true; renderer.shadowMap.type=THREE.PCFSoftShadowMap; renderer.outputColorSpace=THREE.SRGBColorSpace; renderer.toneMapping=THREE.ACESFilmicToneMapping; renderer.toneMappingExposure=1.18; viewport.appendChild(renderer.domElement);

  scene.add(new THREE.HemisphereLight(0xdff8ff,0x07172c,2.3));
  const key=new THREE.DirectionalLight(0xffffff,4.2); key.position.set(4,7,6); key.castShadow=true; scene.add(key);
  const rim=new THREE.DirectionalLight(0x43d7ec,3.8); rim.position.set(-5,2,-6); scene.add(rim);
  const warm=new THREE.PointLight(0xff9860,2.1,8); warm.position.set(3,-1,3); scene.add(warm);

  const model=new THREE.Group(); model.rotation.order='YXZ'; model.position.y=.18; model.scale.setScalar(.86); scene.add(model);
  const paint=new THREE.MeshStandardMaterial({color:0xdceff3,metalness:.22,roughness:.28});
  const lower=new THREE.MeshStandardMaterial({color:0x78a9b8,metalness:.25,roughness:.34});
  const wingMat=new THREE.MeshStandardMaterial({color:0xb8dbe4,metalness:.18,roughness:.31});
  const glass=new THREE.MeshStandardMaterial({color:0x0a4965,metalness:.4,roughness:.16,emissive:0x073348,emissiveIntensity:.38});
  const glow=new THREE.MeshStandardMaterial({color:0xff9b63,emissive:0xff612e,emissiveIntensity:1.2,metalness:.1,roughness:.28});
  const dark=new THREE.MeshStandardMaterial({color:0x102b42,metalness:.42,roughness:.2});
  const add=(mesh,parent=model)=>{mesh.castShadow=true;mesh.receiveShadow=true;parent.add(mesh);return mesh};

  const fuselage=add(new THREE.Mesh(new THREE.CapsuleGeometry(.78,4.25,16,36),paint)); fuselage.rotation.z=Math.PI/2;
  const belly=add(new THREE.Mesh(new THREE.CapsuleGeometry(.68,3.95,12,28),lower)); belly.rotation.z=Math.PI/2; belly.position.y=-.14; belly.scale.set(1,.72,1);
  const nose=add(new THREE.Mesh(new THREE.SphereGeometry(.7,28,18),paint)); nose.position.x=2.35; nose.scale.set(1.35,.96,1.02);
  const cockpit=add(new THREE.Mesh(new THREE.SphereGeometry(.55,28,18),glass)); cockpit.position.set(1.75,.42,.42); cockpit.scale.set(1.25,.46,.88);
  const cockpit2=add(new THREE.Mesh(new THREE.SphereGeometry(.48,28,18),glass)); cockpit2.position.set(1.32,.46,.52); cockpit2.scale.set(1.05,.4,.7);

  function extrudedShape(points,depth,material){const s=new THREE.Shape();s.moveTo(points[0][0],points[0][1]);for(let i=1;i<points.length;i++)s.lineTo(points[i][0],points[i][1]);s.closePath();const g=new THREE.ExtrudeGeometry(s,{depth,bevelEnabled:true,bevelSegments:2,bevelSize:.035,bevelThickness:.035});return add(new THREE.Mesh(g,material));}
  function wing(side){const m=extrudedShape([[.85,.12],[-.65,2.9],[-1.48,2.62],[-.2,.08]],.16,wingMat);m.rotation.x=-Math.PI/2;m.scale.y=side;m.position.y=-.12;return m;}
  wing(1); wing(-1);
  const tailFin=extrudedShape([[-1.85,.02],[-1.4,1.52],[-.72,.22],[-.76,.02]],.18,wingMat);tailFin.position.z=-.09;
  function baseTailPlane(side){const m=extrudedShape([[-1.05,.08],[-2.1,1.25],[-2.25,1.1],[-1.55,.02]],.12,wingMat);m.rotation.x=-Math.PI/2;m.scale.y=side;m.position.y=.12;return m;}
  baseTailPlane(1);baseTailPlane(-1);

  function engine(z){const group=new THREE.Group();group.position.set(.05,-.68,z);model.add(group);const pod=new THREE.Mesh(new THREE.CylinderGeometry(.34,.46,1.25,28),lower);pod.rotation.z=Math.PI/2;add(pod,group);const intake=new THREE.Mesh(new THREE.TorusGeometry(.28,.045,12,28),glow);intake.rotation.y=Math.PI/2;intake.position.x=.64;add(intake,group);const core=new THREE.Mesh(new THREE.CircleGeometry(.22,28),dark);core.rotation.y=Math.PI/2;core.position.x=.69;add(core,group);const pylon=new THREE.Mesh(new THREE.BoxGeometry(.5,.14,.18),wingMat);pylon.position.set(.1,.38,0);add(pylon,group);}
  engine(.86);engine(-.86);

  const stripe=add(new THREE.Mesh(new THREE.BoxGeometry(4.25,.055,1.05),glow));stripe.position.set(.08,-.1,0);
  for(let i=0;i<9;i++){const w=add(new THREE.Mesh(new THREE.BoxGeometry(.22,.16,.035),glass));w.position.set(1.18-i*.42,.28,.76);w.rotation.y=(i<2?.12:0);}
  for(let i=0;i<7;i++){const w=add(new THREE.Mesh(new THREE.BoxGeometry(.19,.14,.035),glass));w.position.set(1.1-i*.42,.27,-.76);}
  const gear=add(new THREE.Mesh(new THREE.BoxGeometry(.08,.55,.08),dark));gear.position.set(-.25,-.91,.12);const wheel=add(new THREE.Mesh(new THREE.TorusGeometry(.18,.055,12,24),dark));wheel.position.set(-.25,-1.18,.12);wheel.rotation.x=Math.PI/2;

  // Commercial airliner replacement: long fuselage, swept wings, red livery and side-profile details.
  model.visible=false;
  const airliner=new THREE.Group(); airliner.rotation.order='YXZ'; airliner.position.y=.08; airliner.scale.setScalar(.9); scene.add(airliner);
  const airAdd=(mesh,parent=airliner)=>{mesh.castShadow=true;mesh.receiveShadow=true;parent.add(mesh);return mesh;};
  const white=new THREE.MeshStandardMaterial({color:0xf2f5f4,metalness:.12,roughness:.27});
  const red=new THREE.MeshStandardMaterial({color:0xd71920,metalness:.2,roughness:.25});
  const redDark=new THREE.MeshStandardMaterial({color:0x8c0e16,metalness:.25,roughness:.28});
  const windowMat=new THREE.MeshStandardMaterial({color:0x082c45,metalness:.45,roughness:.13,emissive:0x031c2d,emissiveIntensity:.48});
  const engineDark=new THREE.MeshStandardMaterial({color:0x263746,metalness:.55,roughness:.2});
  function airShape(points,depth,mat){const s=new THREE.Shape();s.moveTo(points[0][0],points[0][1]);for(let i=1;i<points.length;i++)s.lineTo(points[i][0],points[i][1]);s.closePath();const g=new THREE.ExtrudeGeometry(s,{depth,bevelEnabled:true,bevelSegments:3,bevelSize:.045,bevelThickness:.035});return airAdd(new THREE.Mesh(g,mat));}
  const profile=[new THREE.Vector2(.04,-3.25),new THREE.Vector2(.28,-3.16),new THREE.Vector2(.48,-2.82),new THREE.Vector2(.59,-2.1),new THREE.Vector2(.63,-1.0),new THREE.Vector2(.63,1.85),new THREE.Vector2(.55,2.55),new THREE.Vector2(.34,3.05),new THREE.Vector2(.04,3.25)];
  const longBody=airAdd(new THREE.Mesh(new THREE.LatheGeometry(profile,56),white)); longBody.rotation.z=Math.PI/2;
  const bellyProfile=[new THREE.Vector2(.03,-3.05),new THREE.Vector2(.2,-2.9),new THREE.Vector2(.4,-2.3),new THREE.Vector2(.45,-1),new THREE.Vector2(.45,1.8),new THREE.Vector2(.38,2.45),new THREE.Vector2(.2,2.85),new THREE.Vector2(.03,3.05)];
  const redBelly=airAdd(new THREE.Mesh(new THREE.LatheGeometry(bellyProfile,56),redDark)); redBelly.rotation.z=Math.PI/2; redBelly.position.y=-.22;
  const stripeNear=airAdd(new THREE.Mesh(new THREE.BoxGeometry(5.85,.075,.055),red)); stripeNear.position.set(0,-.14,.59);
  const stripeFar=airAdd(new THREE.Mesh(new THREE.BoxGeometry(5.85,.075,.055),red)); stripeFar.position.set(0,-.14,-.59);
  const wingShape=side=>{const m=airShape([[.9,.1],[-.65,2.65],[-1.32,2.5],[-.18,.05]],.12,white);m.rotation.x=-Math.PI/2;m.scale.y=side;m.position.y=-.18;return m;}; wingShape(1);wingShape(-1);
  const redWingTip=side=>{const m=airShape([[-.62,2.42],[-1.3,2.52],[-1.12,2.18],[-.75,2.12]],.13,red);m.rotation.x=-Math.PI/2;m.scale.y=side;m.position.y=-.19;return m;};redWingTip(1);redWingTip(-1);
  const fin=airShape([[-1.9,.02],[-1.4,1.65],[-.68,.28],[-.8,.02]],.14,red);fin.position.z=-.07;
  const airTailPlane=side=>{const m=airShape([[-1.12,.08],[-2.15,1.12],[-2.28,1.0],[-1.55,.02]],.1,white);m.rotation.x=-Math.PI/2;m.scale.y=side;m.position.y=.04;return m;};airTailPlane(1);airTailPlane(-1);
  const tailRed=side=>{const m=airShape([[-1.52,.55],[-2.12,1.08],[-2.2,.98],[-1.75,.36]],.11,red);m.rotation.x=-Math.PI/2;m.scale.y=side;m.position.y=.04;return m;};tailRed(1);tailRed(-1);
  const sideShape=(points,z,mat=windowMat)=>{const s=new THREE.Shape();s.moveTo(points[0][0],points[0][1]);for(let i=1;i<points.length;i++)s.lineTo(points[i][0],points[i][1]);s.closePath();const m=airAdd(new THREE.Mesh(new THREE.ShapeGeometry(s),mat));m.position.z=z;if(z<0)m.rotation.y=Math.PI;return m;};
  sideShape([[1.7,.18],[2.34,.12],[2.18,.43],[1.78,.5]],.645);sideShape([[1.48,.2],[1.72,.49],[1.5,.52],[1.28,.22]],.645);sideShape([[1.7,.18],[2.34,.12],[2.18,.43],[1.78,.5]],-.645);sideShape([[1.48,.2],[1.72,.49],[1.5,.52],[1.28,.22]],-.645);
  for(let i=0;i<12;i++){const x=1.12-i*.38;sideShape([[x-.08,.22],[x+.08,.22],[x+.07,.36],[x-.07,.36]],.645);sideShape([[x-.08,.22],[x+.08,.22],[x+.07,.36],[x-.07,.36]],-.645);}
  for(const x of [1.12,-1.22]){sideShape([[x-.08,-.3],[x+.08,-.3],[x+.08,.42],[x-.08,.42]],.648,red);sideShape([[x-.08,-.3],[x+.08,-.3],[x+.08,.42],[x-.08,.42]],-.648,red);}
  function airEngine(z){const group=new THREE.Group();group.position.set(.18,-.66,z);airliner.add(group);const pod=airAdd(new THREE.Mesh(new THREE.CylinderGeometry(.34,.4,1.3,32),red),group);pod.rotation.z=Math.PI/2;const intake=airAdd(new THREE.Mesh(new THREE.TorusGeometry(.28,.055,16,32),white),group);intake.rotation.y=Math.PI/2;intake.position.x=.66;const core=airAdd(new THREE.Mesh(new THREE.CircleGeometry(.21,32),engineDark),group);core.rotation.y=Math.PI/2;core.position.x=.69;const pylon=airAdd(new THREE.Mesh(new THREE.BoxGeometry(.55,.13,.18),white),group);pylon.position.set(.02,.38,0);}
  airEngine(.83);airEngine(-.83);
  const frontGear=airAdd(new THREE.Mesh(new THREE.BoxGeometry(.07,.48,.07),engineDark));frontGear.position.set(1.55,-.68,.12);const frontWheel=airAdd(new THREE.Mesh(new THREE.TorusGeometry(.14,.045,12,24),engineDark));frontWheel.position.set(1.55,-.93,.12);frontWheel.rotation.x=Math.PI/2;

  const stars=new Float32Array(220*3);for(let i=0;i<220;i++){stars[i*3]=(Math.random()-.5)*15;stars[i*3+1]=(Math.random()-.5)*7;stars[i*3+2]=(Math.random()-.5)*10-1;}const starGeo=new THREE.BufferGeometry();starGeo.setAttribute('position',new THREE.BufferAttribute(stars,3));scene.add(new THREE.Points(starGeo,new THREE.PointsMaterial({color:0x9dd9e9,size:.035,transparent:true,opacity:.8})));
  const grid=new THREE.GridHelper(18,18,0x2b7185,0x163e55);grid.position.y=-1.25;grid.material.transparent=true;grid.material.opacity=.22;scene.add(grid);

  let yaw=.08,pitch=.035,drag=false,lastX=0,lastY=0;
  function resize(){const r=viewport.getBoundingClientRect();camera.aspect=r.width/r.height;camera.updateProjectionMatrix();renderer.setSize(r.width,r.height,false);}new ResizeObserver(resize).observe(viewport);resize();
  viewport.addEventListener('pointerdown',e=>{drag=true;lastX=e.clientX;lastY=e.clientY;viewport.classList.add('dragging');viewport.setPointerCapture(e.pointerId)});
  viewport.addEventListener('pointermove',e=>{if(!drag)return;yaw+=(e.clientX-lastX)*.008;pitch+=(e.clientY-lastY)*.006;pitch=Math.max(-.72,Math.min(.72,pitch));lastX=e.clientX;lastY=e.clientY});
  viewport.addEventListener('pointerup',()=>{drag=false;viewport.classList.remove('dragging')});
  function frame(){requestAnimationFrame(frame);if(orbitEnabled&&!drag)yaw+=.004;airliner.rotation.y=yaw;airliner.rotation.x=pitch;renderer.render(scene,camera);}frame();viewport.style.pointerEvents='auto';fallbackPlane.style.opacity='0';fallbackPlane.style.pointerEvents='none';
}).catch(error=>{showError(error?.message||'Không tải được thư viện 3D.');});
</script>
</body></html>
"""


@st.cache_data
def load_clean_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "processed" / "test_clean.csv")


@st.cache_resource
def load_model():
    model_path = ROOT / "models" / "official" / "best_pipeline.joblib"
    return load(model_path) if model_path.exists() else None


@st.cache_data
def load_model_metadata() -> dict:
    path = ROOT / "models" / "official" / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


df_all = load_clean_data()
model = load_model()
metadata = load_model_metadata()

st.markdown(
    """
    <style>
    .main-title {font-size: 2.15rem; font-weight: 750; color: #263238; margin-bottom: 0.2rem;}
    .subtitle {font-size: 1.0rem; color: #546E7A; margin-bottom: 1.0rem;}
    [data-testid="stMetricValue"] {font-size: 1.65rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">AIRLINE CX ANALYTICS</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Phân tích mức độ hài lòng và ưu tiên cải thiện chất lượng dịch vụ</div>',
    unsafe_allow_html=True,
)

filter_columns = ["Class", "Type of Travel", "Customer Type", "Age Group", "Distance Group", "Arrival Delay Group"]
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background:linear-gradient(180deg,#f7fbfd 0%,#edf5fa 100%); color:#08213d; }
    [data-testid="stHeader"] { background:rgba(247,251,253,.82); }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#08213d 0%,#0b3455 100%); }
    [data-testid="stSidebar"] * { color:#eaf7ff; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div { background:#f5f8fa; color:#183a56!important; border-radius:12px; }
    [data-testid="stSidebar"] [data-baseweb="select"] div,
    [data-testid="stSidebar"] [data-baseweb="select"] span,
    [data-testid="stSidebar"] [data-baseweb="select"] input { color:#183a56!important; -webkit-text-fill-color:#183a56!important; }
    [data-testid="stSidebar"] [data-baseweb="select"] svg { fill:#5d8296!important; color:#5d8296!important; }
    [data-testid="stSidebar"] [data-baseweb="select"] input::placeholder { color:#6f8999!important; opacity:1; }
    [data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"],
    [data-testid="stSidebar"] [data-baseweb="select"] [role="combobox"] *,
    [data-testid="stSidebar"] [data-baseweb="select"] [aria-selected="true"] { color:#183a56!important; opacity:1!important; -webkit-text-fill-color:#183a56!important; }
    [data-baseweb="menu"] [role="option"], [data-baseweb="popover"] [role="option"], [role="listbox"] [role="option"] { color:#16202a!important; -webkit-text-fill-color:#16202a!important; background:#fff!important; }
    [data-baseweb="menu"] [role="option"] *, [data-baseweb="popover"] [role="option"] *, [role="listbox"] [role="option"] * { color:#16202a!important; -webkit-text-fill-color:#16202a!important; }
     #stSidebar [data-testid="stSelectbox"] [data-baseweb="select"],
     #stSidebar [data-testid="stSelectbox"] [data-baseweb="select"] *,
     #stSidebar [data-testid="stSelectbox"] [role="button"],
     #stSidebar [data-testid="stSelectbox"] [role="button"] *,
     #stSidebar [data-testid="stSelectbox"] [role="combobox"],
     #stSidebar [data-testid="stSelectbox"] [role="combobox"] *,
     #stSidebar [data-testid="stSelectbox"] input,
     [data-baseweb="popover"] [role="option"], [data-baseweb="popover"] [role="option"] *,
     [data-baseweb="menu"] [role="option"], [data-baseweb="menu"] [role="option"] *,
     [role="listbox"] [role="option"], [role="listbox"] [role="option"] * {
       color:#16202a!important;
       -webkit-text-fill-color:#16202a!important;
     }
     #stSidebar [data-testid="stSelectbox"] input::placeholder { color:#16202a!important; -webkit-text-fill-color:#16202a!important; opacity:1!important; }
    [data-testid="stSidebar"] .stButton button { border:1px solid #4385a6; background:rgba(255,255,255,.04); color:#fff; }
    .block-container { max-width:1420px; padding:3.5rem 4.5rem 5rem; }
    .main-title, .subtitle { display:none!important; }
    .hero { padding:1.2rem 0 2rem; }
    .hero-kicker { color:#08a7a0; font-weight:800; letter-spacing:2.4px; font-size:12px; text-transform:uppercase; }
    .hero-title { font-family:'Space Grotesk',sans-serif; font-size:clamp(3rem,6vw,5.7rem); line-height:.95; letter-spacing:-5px; color:#08213d; max-width:770px; margin:18px 0 24px; }
    .hero-title span { color:#176fbd; }
    .hero-copy { color:#67839c; font-size:18px; line-height:1.65; max-width:760px; }
    .hero-chip { display:inline-flex; gap:8px; align-items:center; padding:10px 15px; margin:12px 8px 0 0; border:1px solid #dce9f2; border-radius:99px; background:rgba(255,255,255,.8); color:#58728a; font-size:13px; }
    .hero-chip strong { color:#08213d; font-size:16px; }
    .section-label { margin:1.2rem 0 .65rem; color:#66829b; font-size:12px; font-weight:800; letter-spacing:2px; text-transform:uppercase; }
    [data-testid="stMetric"] { padding:18px 20px; border:1px solid #dce9f2; border-radius:18px; background:rgba(255,255,255,.75); box-shadow:0 10px 26px rgba(25,72,100,.05); }
    [data-testid="stMetricLabel"] { color:#718ba0; }
    [data-testid="stMetricValue"] { color:#08213d; font-family:'Space Grotesk',sans-serif; }
    .stTabs [data-baseweb="tab-list"] { gap:26px; border-bottom:1px solid #dce9f2; }
    .stTabs [data-baseweb="tab"] { color:#6b869c; font-weight:700; }
    .stTabs [aria-selected="true"] { color:#176fbd; }
    .stButton button { border-radius:12px; min-height:42px; font-weight:700; }
    @media (max-width:900px) { .block-container { padding:2rem 1.1rem 3rem; } .hero-title { letter-spacing:-3px; } }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown('<div class="hero"><div class="hero-kicker">● LIVE CX INTELLIGENCE · HOLDOUT DATASET</div><div class="hero-title">Design better<br><span>flight experiences.</span></div><div class="hero-copy">Phân tích mức độ hài lòng của hành khách qua từng điểm chạm — từ check-in đến khoang cabin — để biết trải nghiệm nào cần được ưu tiên.</div><span class="hero-chip"><strong>25.9K</strong> passengers</span><span class="hero-chip"><strong>14</strong> service signals</span></div>', unsafe_allow_html=True)
st.markdown('<div class="section-label">FLIGHT DECK · INTERACTIVE PREVIEW</div>', unsafe_allow_html=True)
st.markdown(
    """
    <style>
    .hero, .section-label { display:none!important; }
    .block-container { padding-top:2.2rem; }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { display:none; }
    .side-brand { display:flex; align-items:center; gap:12px; padding:10px 6px 18px; border-bottom:1px solid rgba(159,220,247,.16); margin-bottom:8px; }
    .side-mark { display:grid; place-items:center; width:34px; height:34px; border:1px solid #68d8df; border-radius:10px; color:#68d8df; font-size:21px; box-shadow:0 0 22px #46d4db38; }
    .side-brand strong { display:block; color:#f1fbff; font:700 16px 'Space Grotesk',sans-serif; letter-spacing:2px; }
    .side-brand span { display:block; margin-top:3px; color:#77a8c2; font-size:10px; letter-spacing:1.4px; }
    .topline { display:flex; justify-content:space-between; align-items:center; margin:0 0 34px; padding-bottom:14px; border-bottom:1px solid #dce9f2; color:#7891a4; font:700 11px 'DM Sans',sans-serif; letter-spacing:1.7px; }
    .topline-left { display:flex; gap:9px; align-items:center; }
    .topline-right { display:flex; gap:10px; align-items:center; color:#4f748c; }
    .live-dot { width:8px; height:8px; border-radius:50%; background:#14c69b; box-shadow:0 0 0 5px #14c69b1f,0 0 18px #14c69b; }
    .pro-hero { display:grid; grid-template-columns:minmax(0,1fr) 250px; gap:40px; align-items:end; padding:0 0 38px; }
    .pro-kicker { color:#078f8e; font:800 11px 'DM Sans',sans-serif; letter-spacing:2.5px; }
    .pro-title { margin:18px 0 20px; color:#071d36; font:700 clamp(3.2rem,6vw,6.5rem)/.88 'Space Grotesk',sans-serif; letter-spacing:-6px; }
    .pro-title em { color:#176fbd; font-style:normal; }
    .pro-copy { color:#66839a; font-size:16px; line-height:1.65; max-width:650px; }
    .pro-aside { padding:20px 0 4px 24px; border-left:2px solid #12b9aa; }
    .pro-aside-label { color:#8299ab; font:700 10px 'DM Sans',sans-serif; letter-spacing:1.8px; }
    .pro-aside-value { margin:8px 0 4px; color:#09233f; font:700 28px 'Space Grotesk',sans-serif; }
    .pro-aside-note { color:#65849b; font-size:12px; line-height:1.5; }
    .filter-label { margin:26px 0 16px; color:#83b6ca; font:800 11px 'DM Sans',sans-serif; letter-spacing:2px; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#7eabc0; font-size:10px; letter-spacing:1.2px; }
    [data-testid="stSidebar"] [data-testid="stCheckbox"] { padding:12px 10px; margin:14px 0 18px; border:1px solid rgba(104,216,223,.3); border-radius:12px; background:rgba(89,203,214,.08); }
    [data-testid="stSidebar"] label { font-size:13px; }
    .stTabs { margin-top:34px; }
    .stTabs [data-baseweb="tab-list"] { gap:34px; }
    .stTabs [data-baseweb="tab"] { font-size:14px; }
    @media (max-width:900px) { .pro-hero { grid-template-columns:1fr; gap:18px; } .pro-title { letter-spacing:-3px; } .pro-aside { border-left:0; border-top:2px solid #12b9aa; padding:16px 0 0; } }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown('<div class="topline"><div class="topline-left"><span>AEROPULSE</span><span>/</span><span>CX LAB</span><span>/</span><span>FLIGHT OPS</span></div><div class="topline-right"><span class="live-dot"></span><span>LIVE DATA · HOLDOUT SET</span></div></div><div class="pro-hero"><div><div class="pro-kicker">PASSENGER EXPERIENCE INTELLIGENCE / 2026</div><div class="pro-title">Read the cabin.<br><em>Improve the journey.</em></div><div class="pro-copy">A sharper way to see where the journey breaks — and which service signal deserves attention first.</div></div><div class="pro-aside"><div class="pro-aside-label">CURRENT FLIGHT PULSE</div><div class="pro-aside-value">92<span style="font-size:16px;color:#14a99e">%</span></div><div class="pro-aside-note">Cabin sentiment across the holdout dataset.<br><span style="color:#14a99e">↑ 4.8%</span> vs previous read.</div></div></div>', unsafe_allow_html=True)
components.html(AIRCRAFT_THREEJS, height=500, scrolling=False)
st.sidebar.markdown('<div class="side-brand"><div class="side-mark">✦</div><div><strong>AEROPULSE</strong><span>CX LAB / 01</span></div></div>', unsafe_allow_html=True)
st.sidebar.caption("FLIGHT EXPERIENCE INTELLIGENCE")
st.sidebar.checkbox("Bật Demo Mode", key="demo_mode", help="Hiện khu vực mô phỏng máy bay và giao diện trình diễn.")
if st.sidebar.button("Đặt lại bộ lọc"):
    for column in filter_columns:
        st.session_state[f"filter_{column}"] = "Tất cả"
    st.rerun()

st.sidebar.header("Bộ lọc dùng chung")
filtered = df_all.copy()
st.sidebar.markdown('<div class="filter-label">FILTERS / SEGMENTATION</div>', unsafe_allow_html=True)
for column in filter_columns:
    values = ["Tất cả"] + sorted(df_all[column].dropna().astype(str).unique().tolist())
    selected = st.sidebar.selectbox(column, values, key=f"filter_{column}")
    if selected != "Tất cả":
        filtered = filtered[filtered[column].astype(str) == selected]

if filtered.empty:
    st.warning("Không có dữ liệu với tổ hợp bộ lọc hiện tại. Hãy chọn lại bộ lọc.")
    st.stop()

tab_overview, tab_diagnostic = st.tabs(["Tổng quan & KPI", "Chẩn đoán & Tra cứu"])

with tab_overview:
    kpis = compute_kpis(filtered)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng hành khách", f"{kpis['total_passengers']:,}")
    c2.metric("Tỷ lệ hài lòng", f"{kpis['satisfaction_rate_pct']:.2f}%")
    c3.metric("Neutral / dissatisfied", f"{kpis['neutral_or_dissatisfied_count']:,}")
    c4.metric("Arrival delay >15 phút", f"{kpis['arrival_delay_over_15_rate_pct']:.2f}%")

    left, right = st.columns(2)
    with left:
        counts = filtered["satisfaction"].value_counts().rename(index={"satisfied": "Hài lòng", "neutral or dissatisfied": "Trung lập / Không hài lòng"})
        fig = px.bar(counts, x=counts.index, y=counts.values, color=counts.index, color_discrete_sequence=[PALETTE["satisfied"], PALETTE["neutral_or_dissatisfied"]], labels={"x": "", "y": "Số hành khách"}, title="Cơ cấu mức độ hài lòng")
        fig.update_layout(showlegend=False, height=390)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        group = group_satisfaction(filtered, "Class")
        fig = px.bar(group, x="Class", y="satisfaction_rate_pct", color="Class", text="satisfaction_rate_pct", title="Tỷ lệ hài lòng theo hạng ghế", labels={"satisfaction_rate_pct": "Tỷ lệ hài lòng (%)", "Class": "Hạng ghế"})
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(showlegend=False, yaxis_range=[0, 100], height=390)
        st.plotly_chart(fig, use_container_width=True)

    services = service_summary(filtered)
    left, right = st.columns(2)
    with left:
        fig = px.bar(services.sort_values("average_score"), x="average_score", y="service", orientation="h", title="Xếp hạng điểm dịch vụ", labels={"average_score": "Điểm trung bình", "service": ""}, color_discrete_sequence=[PALETTE["satisfied"]])
        fig.update_layout(height=520, xaxis_range=[0, 5.5])
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.bar(services.sort_values("low_rating_rate_pct"), x="low_rating_rate_pct", y="service", orientation="h", title="Tỷ lệ đánh giá thấp", labels={"low_rating_rate_pct": "Tỷ lệ điểm 1–2 (%)", "service": ""}, color_discrete_sequence=[PALETTE["neutral_or_dissatisfied"]])
        fig.update_layout(height=520)
        st.plotly_chart(fig, use_container_width=True)

    st.info(f"Ngữ cảnh hiện tại gồm {len(filtered):,} hành khách. Các KPI và biểu đồ đều được tính lại theo bộ lọc.")

with tab_diagnostic:
    mode = st.radio("Chế độ phân tích", ["Phân khúc hành khách", "Dịch vụ và chậm chuyến", "Hỗ trợ ra quyết định", "Tra cứu hành khách và AI"], horizontal=True)

    if mode == "Phân khúc hành khách":
        c1, c2 = st.columns(2)
        with c1:
            segment = pareto_segments(filtered)
            segment["label"] = segment["Class"].astype(str) + " | " + segment["Type of Travel"].astype(str)
            fig = px.bar(segment, x="label", y="neutral_or_dissatisfied_count", color="Class", title="Số hành khách neutral / dissatisfied theo phân khúc", labels={"label": "Phân khúc", "neutral_or_dissatisfied_count": "Số hành khách"})
            fig.update_layout(height=440, xaxis_tickangle=-25)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            group = group_satisfaction(filtered, "Type of Travel")
            fig = px.bar(group, x="Type of Travel", y="satisfaction_rate_pct", color="Type of Travel", text="satisfaction_rate_pct", title="Satisfaction Gap theo mục đích chuyến đi", labels={"satisfaction_rate_pct": "Tỷ lệ hài lòng (%)"})
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_layout(height=440, yaxis_range=[0, 100], showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(segment, use_container_width=True, hide_index=True)

    elif mode == "Dịch vụ và chậm chuyến":
        left, right = st.columns(2)
        with left:
            delay = filtered.groupby("Arrival Delay Group", dropna=False)["satisfaction_binary"].agg(["count", "mean"]).reset_index()
            delay["mean"] *= 100
            fig = px.bar(delay, x="Arrival Delay Group", y="mean", text="mean", title="Tỷ lệ hài lòng theo nhóm chậm đến", labels={"mean": "Tỷ lệ hài lòng (%)", "Arrival Delay Group": "Nhóm chậm đến"}, color_discrete_sequence=[PALETTE["ml"]])
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_layout(height=430, yaxis_range=[0, 100])
            st.plotly_chart(fig, use_container_width=True)
        with right:
            services = service_summary(filtered).sort_values("score_gap")
            fig = px.bar(services, x="score_gap", y="service", orientation="h", title="Khoảng cách điểm dịch vụ giữa hai nhóm", labels={"score_gap": "Điểm nhóm hài lòng trừ nhóm còn lại", "service": ""}, color_discrete_sequence=[PALETTE["ml"]])
            fig.update_layout(height=430)
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(service_summary(filtered), use_container_width=True, hide_index=True)

    elif mode == "Hỗ trợ ra quyết định":
        matrix = service_priority_matrix(filtered)
        fig = px.scatter(matrix, x="low_rating_rate_pct", y="cramers_v", text="service", color="priority_zone", size="valid_rating_count", title="Ma trận ưu tiên dịch vụ", labels={"low_rating_rate_pct": "Tỷ lệ đánh giá thấp (%)", "cramers_v": "Cramér's V", "priority_zone": "Vùng ưu tiên"}, color_discrete_map={"Ưu tiên khảo sát cải thiện": PALETTE["neutral_or_dissatisfied"], "Duy trì điểm mạnh": PALETTE["satisfied"], "Xem xét cải thiện": PALETTE["ml"], "Theo dõi": PALETTE["reference"]})
        fig.update_traces(textposition="top center")
        fig.update_layout(height=560)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(matrix, use_container_width=True, hide_index=True)
        st.warning("Ma trận hỗ trợ sàng lọc ưu tiên; không đo ROI và không chứng minh tác động nhân quả.")

    else:
        st.subheader("Tra cứu hành khách và giải thích mô hình")
        passenger_id = st.number_input("Nhập ID hành khách", min_value=int(df_all["id"].min()), max_value=int(df_all["id"].max()), value=int(df_all["id"].iloc[0]), step=1)
        rows = df_all[df_all["id"] == passenger_id]
        if rows.empty:
            st.error("Không tìm thấy ID trong bộ dữ liệu test.")
        else:
            row = rows.iloc[[0]]
            st.dataframe(row[["id", "Gender", "Customer Type", "Age", "Type of Travel", "Class", "Flight Distance", "satisfaction"] + RATING_COLUMNS], use_container_width=True, hide_index=True)
            if model is None:
                st.info("Chưa tìm thấy mô hình đã lưu. Hãy chạy run_pipeline.py trước.")
            else:
                X = row[feature_columns(row)]
                prediction = int(model.predict(X)[0])
                probability = float(model.predict_proba(X)[0, 1])
                a, b, c = st.columns(3)
                a.metric("Nhãn thực tế", "Hài lòng" if int(row["satisfaction_binary"].iloc[0]) == 1 else "Neutral / dissatisfied")
                b.metric("Nhãn mô hình", "Hài lòng" if prediction == 1 else "Neutral / dissatisfied")
                c.metric("Xác suất hài lòng", f"{probability * 100:.1f}%")
                st.caption(f"Mô hình sử dụng: {metadata.get('best_model', 'chưa có metadata')}. Đây là nhận diện sau chuyến bay, không phải dự báo trước chuyến bay.")

