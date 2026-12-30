"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";

// tools/rally_video.py's padding convention: show the serve toss before f0 and the
// landing after f1, not just the raw touch-to-touch window.
const PRE_S = 2.5;
const POST_S = 1.5;
const SPEEDS = [0.25, 0.5, 1, 2];
const SPEED_LABELS = { 0.25: "\u00bc\u00d7", 0.5: "\u00bd\u00d7", 1: "1\u00d7", 2: "2\u00d7" };

function fmt(v) {
  if (v == null) return "\u2013";
  if (typeof v === "number") return Number.isInteger(v) ? v : v.toFixed(2);
  return String(v);
}

function fmtPct(v) {
  return v == null ? "\u2013" : `${Math.round(v * 100)}%`;
}

function fmtDuration(s) {
  if (!s) return null;
  const m = Math.floor(s / 60), sec = Math.round(s % 60).toString().padStart(2, "0");
  return `${m}:${sec}`;
}

// tools/events.py's report(): the two rows a team sees facing the net (4-3-2 at the net, 5-6-1 back).
const ZONE_ROWS = [[4, 3, 2], [5, 6, 1]];

// core/scene3d/rallies.py's own winner sentinel (-1 near, +1 far, None unknown) - rallies.json
// stores it raw, so it needs the same humanizing core/events.py's TEAM dict already does.
const TEAM = { "-1": "near", "1": "far" };

// standalone court minimap: core/geometry/court.py's LENGTH=18, WIDTH=9, ATTACK=3 (half-length/
// -width here since xyz is centered on the court) - the real court rectangle drawn inside the
// view. The visible area itself is wider than that rectangle (same convention as the baked
// --debug overlay's MiniTop and tools/ball3d_run.py's plot()): serves are often struck a few
// meters behind the baseline, and digs/out-of-bounds plays land outside the lines, so a view
// box sized to exactly the court would make every normal play look like it's flying off the edge.
const HALF_L = 9, HALF_W = 4.5, ATTACK_M = 3;
const VIEW_L = 14, VIEW_W = 7;           // half-extents of the visible area, in meters
const BALL_TRAIL_S = 1.5;                // seconds of ball trail behind the current frame

function courtX(x) { return ((x + VIEW_L) / (2 * VIEW_L)) * 100; }
function courtY(y) { return ((VIEW_W - y) / (2 * VIEW_W)) * 50; }

// a row's frame is always index 0 - works for ballPath ([frame, x, y]) and one player's own rows
// ([frame, id, x, y]) alike, each sorted ascending by frame.
function nearestByFrame(path, frame) {
  if (!path.length) return null;
  let lo = 0, hi = path.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (path[mid][0] < frame) lo = mid + 1; else hi = mid;
  }
  return Math.abs(path[lo][0] - frame) <= 2 ? lo : null;
}

// playerPath (tools/publish_media.py's _player_path): [frame, jersey_number, x, y], numbered
// players only (an unnamed tracker fragment has nothing else in the gallery to tie it to), grouped
// by player into per-player arrays (each ascending by frame, but not globally sorted across players).
function groupByPlayer(path) {
  const m = new Map();
  for (const row of path) {
    if (!m.has(row[1])) m.set(row[1], []);
    m.get(row[1]).push(row);
  }
  return m;
}

function CourtMap({ touches, ballPath, playerPath, fps, currentFrame, activeTouchIdx, onSeekTouch, showPlayers }) {
  const idx = nearestByFrame(ballPath, currentFrame);
  const ball = idx != null ? ballPath[idx] : null;
  let trail = [];
  if (ball) {
    const maxGapFrames = Math.max(3, BALL_TRAIL_S * fps);
    let start = idx;
    while (start > 0 && ball[0] - ballPath[start - 1][0] <= maxGapFrames) start--;
    trail = ballPath.slice(start, idx + 1);
  }
  const playersById = useMemo(() => groupByPlayer(playerPath), [playerPath]);
  const players = [];
  if (showPlayers) {
    for (const rows of playersById.values()) {
      const pIdx = nearestByFrame(rows, currentFrame);
      if (pIdx != null) players.push(rows[pIdx]);
    }
  }
  const floorX0 = courtX(-HALF_L), floorX1 = courtX(HALF_L);
  const floorY0 = courtY(HALF_W), floorY1 = courtY(-HALF_W);
  return (
    <svg className="court-map" viewBox="-2 -2 104 54" preserveAspectRatio="xMidYMid meet">
      <rect x="0" y="0" width="100" height="50" className="out-of-bounds" />
      <rect x={floorX0} y={floorY0} width={floorX1 - floorX0} height={floorY1 - floorY0} className="court-floor" />
      <line x1={courtX(0)} y1={floorY0} x2={courtX(0)} y2={floorY1} className="net-line" />
      <line x1={courtX(-ATTACK_M)} y1={floorY0} x2={courtX(-ATTACK_M)} y2={floorY1} className="attack-line" />
      <line x1={courtX(ATTACK_M)} y1={floorY0} x2={courtX(ATTACK_M)} y2={floorY1} className="attack-line" />
      {trail.length > 1 && (
        <polyline className="ball-trail" points={trail.map((p) => `${courtX(p[1])},${courtY(p[2])}`).join(" ")} />
      )}
      {players.map((p) => (
        <g key={p[1]} className="player-dot">
          <circle cx={courtX(p[2])} cy={courtY(p[3])} r="2.4" />
          <text x={courtX(p[2])} y={courtY(p[3])} dy="-3.2">{p[1]}</text>
        </g>
      ))}
      {ball && <circle className="ball-dot" cx={courtX(ball[1])} cy={courtY(ball[2])} r="2.2" />}
      {touches.map((t, i) => t.xyz ? (
        <circle key={i} className={`touch-dot kind-${t.kind}${activeTouchIdx === i ? " on" : ""}`}
          cx={courtX(t.xyz[0])} cy={courtY(t.xyz[1])} r={activeTouchIdx === i ? 3.2 : 2.2}
          onClick={() => onSeekTouch(t, i)}>
          <title>{t.kind}{t.toucher?.number != null ? ` #${t.toucher.number}` : ""}</title>
        </circle>
      ) : null)}
    </svg>
  );
}

// warn (low positive%) -> good (high): same two colors the rest of the UI already uses for state.
function heatColor(positive) {
  if (positive == null) return "transparent";
  const warn = [251, 191, 36], good = [52, 211, 153];
  const t = Math.max(0, Math.min(1, positive));
  const [r, g, b] = [0, 1, 2].map((i) => Math.round(warn[i] + (good[i] - warn[i]) * t));
  return `rgba(${r}, ${g}, ${b}, 0.38)`;
}

function ZoneHeatmap({ side, byZone }) {
  if (!byZone) return null;
  return (
    <div className={`zone-heatmap ${side}`}>
      <div className="zone-heatmap-label">net</div>
      {ZONE_ROWS.map((row, i) => (
        <div className="zone-row" key={i}>
          {row.map((z) => {
            const g = byZone[z] ?? byZone[String(z)];
            return (
              <div className="zone-cell" key={z} style={{ background: heatColor(g?.positive) }}>
                <span className="zone-num">{z}</span>
                <span className="zone-n">{fmt(g?.n ?? 0)}</span>
                <span className="zone-pct">{fmtPct(g?.positive)}</span>
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

function PlayerStats({ players }) {
  const rows = Object.entries(players || {}).sort(
    ([ka, a], [kb, b]) => String(a.team).localeCompare(String(b.team)) || ka.padStart(3, "0").localeCompare(kb.padStart(3, "0"))
  );
  if (!rows.length) return null;
  return (
    <div className="panel">
      <h2>Players</h2>
      <div className="player-table">
        {rows.map(([num, p]) => (
          <div className={`player-row ${p.team}`} key={num}>
            <div className="player-id">
              <span className="player-num">#{num}</span>
              <span className="player-team">{p.team}</span>
            </div>
            <div className="player-cell"><span className="k">Receptions</span><span className="v">{fmt(p.reception?.n)} ({fmtPct(p.reception?.positive)})</span></div>
            <div className="player-cell"><span className="k">Attacks</span><span className="v">{fmt(p.attack?.kills)}/{fmt(p.attack?.attempts)} (eff {fmt(p.attack?.efficiency)})</span></div>
            <div className="player-cell"><span className="k">Attack speed</span><span className="v">{fmt(p.attack?.avg_speed_mps)}/{fmt(p.attack?.max_speed_mps)} m/s</span></div>
            <div className="player-cell"><span className="k">Serve speed</span><span className="v">{fmt(p.serve_avg_speed_mps)}/{fmt(p.serve_max_speed_mps)} m/s</span></div>
            <div className="player-cell"><span className="k">Jump height</span><span className="v">{fmt(p.jump?.avg_m)}/{fmt(p.jump?.max_m)} m</span></div>
          </div>
        ))}
      </div>
      <div className="stat-line player-note">
        <span className="k">Attack/serve speed: avg/max. Jump height: avg/max of {rows.length ? "detected jumps (gravity-fit, see README)" : "\u2013"}.</span>
      </div>
    </div>
  );
}

export default function RallyPlayer({ stem, fps, videoUrl, viewerUrl, rallies, touches, stats, ballPath = [], playerPath = [] }) {
  const videoRef = useRef(null);
  const iframeRef = useRef(null);
  const fsRef = useRef(null); // fullscreen target: stage + strip + transport, so the bar comes along
  const rallyEndRef = useRef(null);
  const rallyStartRef = useRef(null); // where a loop (hitting rallyEndRef during playback) rewinds to
  const pendingSeekRef = useRef(null); // a 3D->video switch can't set currentTime until the <video> remounts
  // kept in sync with state by the effect near the bottom, so the keydown effect (mounted once)
  // always reads the live value instead of whatever it closed over at mount.
  const viewRef = useRef("video");
  const rallyTouchesRef = useRef([]);
  const selectedIdxRef = useRef(null);
  const activeTouchIdxRef = useRef(-1);

  const [selectedIdx, setSelectedIdx] = useState(null);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [paused, setPaused] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [view, setView] = useState("video"); // "video" | "3d"
  const [showPlayers, setShowPlayers] = useState(true);
  const [duration, setDuration] = useState(0); // whole clip, s - for the full-clip overview bar
  const [viewerFrame, setViewerFrame] = useState(0);
  // a fresh value per mount, not per deploy: R2's public r2.dev domain sits behind Cloudflare's
  // edge cache, which doesn't get purged just because the origin object was replaced - a stale
  // edge node can keep serving an old ball3d_view.html indefinitely otherwise, regardless of any
  // Cache-Control the upload sets (that only governs whether a *future* fetch may be cached, not
  // whether an already-cached one gets evicted). A unique query value is a cache key Cloudflare
  // (or the browser) has never seen, so there is nothing stale to serve.
  const [viewerNonce, setViewerNonce] = useState(0);
  // which moment is highlighted in the Moments panel - set directly by seekToTouch/playRally, not
  // derived from the video's timeupdate: that event isn't reliable for a programmatic seek on a
  // paused video (sometimes just doesn't fire), which is why both "n" and the highlight used to
  // freeze after one press - this has no dependency on the video ever confirming the seek.
  const [activeTouchIdx, setActiveTouchIdx] = useState(-1);

  // only for a *warm* iframe (already mounted): postMessage seeks it without touching `src`,
  // so it never reloads - that reload-on-every-frame was why 3D playback kept stopping mid-play
  // (the live-position broadcast used to also set viewerFrame, which is baked into the src URL).
  function seekViewer(frame) {
    setCurrentTime(frame / fps);
    iframeRef.current?.contentWindow?.postMessage({ type: "vv3d-seek", frame }, "*");
  }

  function seekToTouch(t, idx) {
    setActiveTouchIdx(idx);
    if (viewRef.current === "3d") { seekViewer(t.frame); return; }
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    v.currentTime = t.time_s;
  }

  function jumpToNextMoment() {
    const touches = rallyTouchesRef.current;
    if (!touches.length) return;
    const idx = (activeTouchIdxRef.current + 1 + touches.length) % touches.length;
    seekToTouch(touches[idx], idx);
  }

  function jumpToPrevMoment() {
    const touches = rallyTouchesRef.current;
    if (!touches.length) return;
    const cur = activeTouchIdxRef.current;
    const idx = cur <= 0 ? touches.length - 1 : cur - 1;
    seekToTouch(touches[idx], idx);
  }

  function jumpRally(delta) {
    const idx = selectedIdxRef.current;
    if (idx == null) return;
    const next = idx + delta;
    if (next >= 0 && next < rallies.length) playRally(next);
  }

  function jumpSeconds(deltaSec) {
    if (viewRef.current === "3d") {
      iframeRef.current?.contentWindow?.postMessage({ type: "vv3d-step", delta: Math.round(deltaSec * fps) }, "*");
      return;
    }
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    rallyEndRef.current = null;
    v.currentTime = Math.max(0, v.currentTime + deltaSec);
  }

  function playRally(idx) {
    const r = rallies[idx];
    setSelectedIdx(idx);
    setActiveTouchIdx(-1);
    const start = Math.max(0, r.f0 / fps - PRE_S);
    rallyStartRef.current = start;
    rallyEndRef.current = r.f1 / fps + POST_S;
    if (viewRef.current === "3d") { seekViewer(r.f0); return; }
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = start;
    v.play();
  }

  function stepFrame(delta) {
    if (viewRef.current === "3d") {
      iframeRef.current?.contentWindow?.postMessage({ type: "vv3d-step", delta }, "*");
      return;
    }
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    rallyEndRef.current = null;
    v.currentTime = Math.max(0, v.currentTime + delta / fps);
  }

  function openViewer() {
    if (viewRef.current === "3d") return;
    const v = videoRef.current;
    setViewerFrame(v ? Math.round(v.currentTime * fps) : 0);
    setViewerNonce(Date.now());
    v?.pause();
    setView("3d");
  }

  function backToVideo() {
    if (viewRef.current === "video") return;
    pendingSeekRef.current = currentTime;
    setView("video");
  }

  function togglePlay() {
    if (viewRef.current === "3d") {
      iframeRef.current?.contentWindow?.postMessage({ type: "vv3d-toggle-play" }, "*");
      return;
    }
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) v.play();
    else v.pause();
  }

  function setSpeed(rate) {
    setPlaybackRate(rate);
    if (viewRef.current === "3d") {
      iframeRef.current?.contentWindow?.postMessage({ type: "vv3d-speed", rate }, "*");
      return;
    }
    if (videoRef.current) videoRef.current.playbackRate = rate;
  }

  function toggleFullscreen() {
    const el = fsRef.current;
    if (!el) return;
    if (document.fullscreenElement) document.exitFullscreen();
    else (el.requestFullscreen || el.webkitRequestFullscreen)?.call(el);
  }

  useEffect(() => {
    const v = videoRef.current;
    if (!v || rallies.length === 0) return;
    const r = rallies[0];
    setSelectedIdx(0);
    const start = Math.max(0, r.f0 / fps - PRE_S);
    rallyStartRef.current = start;
    rallyEndRef.current = r.f1 / fps + POST_S;
    const onLoaded = () => { v.currentTime = start; };
    v.addEventListener("loadedmetadata", onLoaded, { once: true });
    return () => v.removeEventListener("loadedmetadata", onLoaded);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    const onTimeUpdate = () => {
      setCurrentTime(v.currentTime);
      if (rallyEndRef.current != null && v.currentTime >= rallyEndRef.current) {
        v.currentTime = rallyStartRef.current ?? 0;
        setActiveTouchIdx(-1);
      }
    };
    const onPlay = () => setPaused(false);
    const onPause = () => setPaused(true);
    const onLoadedMeta = () => setDuration(v.duration || 0);
    v.addEventListener("timeupdate", onTimeUpdate);
    v.addEventListener("play", onPlay);
    v.addEventListener("pause", onPause);
    if (v.readyState >= 1) setDuration(v.duration || 0);
    else v.addEventListener("loadedmetadata", onLoadedMeta, { once: true });
    // we just remounted (video <-> 3D swaps the element out) - apply a seek a view switch queued
    if (pendingSeekRef.current != null) {
      const t = pendingSeekRef.current;
      pendingSeekRef.current = null;
      const apply = () => { v.currentTime = t; };
      if (v.readyState >= 1) apply();
      else v.addEventListener("loadedmetadata", apply, { once: true });
    }
    return () => {
      v.removeEventListener("timeupdate", onTimeUpdate);
      v.removeEventListener("play", onPlay);
      v.removeEventListener("pause", onPause);
      v.removeEventListener("loadedmetadata", onLoadedMeta);
    };
  }, [view]);

  // timeupdate alone (a few times a second) makes the playhead crawl in steps - while playing,
  // poll every animation frame instead for a smooth sweep across the strip.
  useEffect(() => {
    if (view !== "video" || paused) return;
    let raf;
    const tick = () => {
      const v = videoRef.current;
      if (v) setCurrentTime(v.currentTime);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [view, paused]);

  // the 3D viewer (tools/ball3d_viewer.html) posts its live frame every tick, since it's a
  // self-contained iframe with its own render loop - this is the only way to know where it is.
  useEffect(() => {
    function onMessage(e) {
      if (!e.data || e.data.type !== "vv3d-frame") return;
      setCurrentTime(e.data.frame / fps);
      setPaused(!e.data.playing);
      if (e.data.playing && rallyEndRef.current != null && e.data.frame / fps >= rallyEndRef.current) {
        // vv3d-seek always pauses the viewer (tools/ball3d_viewer.html), so resume right after -
        // that's what keeps this a loop instead of a seek-then-stop.
        seekViewer(Math.round((rallyStartRef.current ?? 0) * fps));
        iframeRef.current?.contentWindow?.postMessage({ type: "vv3d-toggle-play" }, "*");
        setActiveTouchIdx(-1);
      }
    }
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fps]);

  // mounted once (deps never change) - every handler it calls reads live refs, not closed-over
  // state, so it stays correct without having to re-subscribe on every play/seek/view change.
  useEffect(() => {
    function onKey(e) {
      if (e.key === "n" || e.key === "N") { e.preventDefault(); jumpToNextMoment(); return; }
      if (e.key === "b" || e.key === "B") { e.preventDefault(); jumpToPrevMoment(); return; }
      if (e.key === "f" || e.key === "F") { e.preventDefault(); toggleFullscreen(); return; }
      if (e.key === " ") { e.preventDefault(); togglePlay(); return; }
      if (e.key === ",") { e.preventDefault(); stepFrame(-1); return; }
      if (e.key === ".") { e.preventDefault(); stepFrame(1); return; }
      if (e.key === "ArrowLeft") { e.preventDefault(); jumpSeconds(-5); return; }
      if (e.key === "ArrowRight") { e.preventDefault(); jumpSeconds(5); return; }
      if (e.key === "ArrowUp") { e.preventDefault(); jumpRally(-1); return; }
      if (e.key === "ArrowDown") { e.preventDefault(); jumpRally(1); return; }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fps]);

  const selected = selectedIdx != null ? rallies[selectedIdx] : null;
  let windowStart = 0;
  let windowEnd = 0;
  let rallyTouches = [];
  if (selected) {
    windowStart = Math.max(0, selected.f0 / fps - PRE_S);
    windowEnd = selected.f1 / fps + POST_S;
    rallyTouches = touches.filter((t) => t.frame >= selected.f0 && t.frame <= selected.f1);
  }
  const span = windowEnd - windowStart;
  const maxRallyS = rallies.length ? Math.max(...rallies.map((r) => (r.f1 - r.f0) / fps)) : 0;

  // click anywhere on the strip (not just a mark) to scrub to that time
  function seekToStripPosition(e) {
    if (!selected || span <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const pct = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const t = windowStart + pct * span;
    setActiveTouchIdx(-1);
    if (viewRef.current === "3d") { seekViewer(Math.round(t * fps)); return; }
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    v.currentTime = t;
  }

  // the whole-clip overview bar: click a chapter (or the gap next to it) to jump there. Inside a
  // rally, that's the same as clicking its Rallies row; in dead time, just seek (no rally to select).
  function seekToOverviewPosition(e) {
    if (!duration) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const pct = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const t = pct * duration;
    const frame = Math.round(t * fps);
    const idx = rallies.findIndex((r) => frame >= r.f0 && frame <= r.f1);
    if (idx !== -1) { playRally(idx); return; }
    rallyEndRef.current = null;
    setActiveTouchIdx(-1);
    if (viewRef.current === "3d") { seekViewer(frame); return; }
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    v.currentTime = t;
  }

  const overviewPlayheadPct = duration > 0 ? Math.min(100, Math.max(0, (currentTime / duration) * 100)) : null;

  const playheadPct = selected && span > 0
    ? Math.min(100, Math.max(0, ((currentTime - windowStart) / span) * 100))
    : null;
  const currentFrame = Math.round(currentTime * fps);

  useEffect(() => {
    viewRef.current = view;
    selectedIdxRef.current = selectedIdx;
    rallyTouchesRef.current = rallyTouches;
    activeTouchIdxRef.current = activeTouchIdx;
  });

  return (
    <div className="wrap">
      <header>
        <Link href="/" className="nav-back">&larr; Gallery</Link>
        <h1>{stem} <span>/ rally player</span></h1>
        <div className="sub">
          {rallies.length} {rallies.length === 1 ? "rally" : "rallies"}
          {fmtDuration(duration) && ` \u00b7 ${fmtDuration(duration)}`}
        </div>
      </header>

      <div className="layout">
        <div className="main-col" ref={fsRef}>
          <div className="stage">
            {view === "video" ? (
              <video ref={videoRef} src={videoUrl} preload="metadata" />
            ) : (
              <iframe
                ref={iframeRef}
                src={`${viewerUrl}?frame=${viewerFrame}&v=${viewerNonce}`}
                title="3D render"
              />
            )}
            <button className="fs-btn" onClick={toggleFullscreen} aria-label="Fullscreen" title="Fullscreen">
              <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M8 3H5a2 2 0 0 0-2 2v3M16 3h3a2 2 0 0 1 2 2v3M8 21H5a2 2 0 0 1-2-2v-3M16 21h3a2 2 0 0 0 2-2v-3" />
              </svg>
            </button>
          </div>

          {duration > 0 && rallies.length > 0 && (
            <div className="overview" onClick={seekToOverviewPosition}>
              {overviewPlayheadPct != null && <div className="overview-playhead" style={{ left: `${overviewPlayheadPct}%` }} />}
              {rallies.map((r, i) => {
                const left = (r.f0 / fps / duration) * 100;
                const width = Math.max(0.3, ((r.f1 - r.f0) / fps / duration) * 100);
                return (
                  <button key={i} className={`chapter${selectedIdx === i ? " on" : ""}`}
                    style={{ left: `${left}%`, width: `${width}%` }}
                    title={`#${i + 1} ${r.end}`}
                    onClick={(e) => { e.stopPropagation(); playRally(i); }} />
                );
              })}
            </div>
          )}

          {selected && (
            <div className="strip" onClick={seekToStripPosition}>
              {playheadPct != null && <div className="playhead" style={{ left: `${playheadPct}%` }} />}
              {rallyTouches.length > 0 ? rallyTouches.map((t, i) => {
                const pct = Math.min(100, Math.max(0, ((t.time_s - windowStart) / span) * 100));
                return (
                  <button key={i} className={`mark kind-${t.kind}`} style={{ left: `${pct}%` }} title={t.kind}
                    onClick={(e) => { e.stopPropagation(); seekToTouch(t, i); }} />
                );
              }) : <span className="empty">No touches recorded for this rally</span>}
            </div>
          )}

          <div className="transport">
            <button className="play" onClick={togglePlay}>{paused ? "Play" : "Pause"}</button>
            <div className="group">
              <button onClick={() => stepFrame(-1)}>&laquo; frame</button>
              <button onClick={() => stepFrame(1)}>frame &raquo;</button>
            </div>
            <div className="group">
              {SPEEDS.map((s) => (
                <button key={s} aria-pressed={playbackRate === s} onClick={() => setSpeed(s)}>
                  {SPEED_LABELS[s]}
                </button>
              ))}
            </div>
            <span className="readout">frame {currentFrame} &middot; {currentTime.toFixed(2)}s</span>
            {viewerUrl && (
              <div className="view-tabs">
                <button aria-pressed={view === "video"} onClick={backToVideo}>Video</button>
                <button aria-pressed={view === "3d"} onClick={openViewer}>3D render</button>
              </div>
            )}
          </div>
        </div>

        <div className="side-col">
          <div className="panel">
            <h2>Rallies</h2>
            {rallies.length > 0 ? (
              <div className="rallies">
                {rallies.map((r, i) => {
                  const durS = (r.f1 - r.f0) / fps;
                  return (
                    <button
                      key={i}
                      className={`rally-row${selectedIdx === i ? " on" : ""}`}
                      onClick={() => playRally(i)}
                      title={`${durS.toFixed(1)}s`}
                    >
                      <span className="idx">#{i + 1}</span>
                      <span className="meta">{r.end}{r.winner != null ? ` \u00b7 won by ${TEAM[r.winner] ?? r.winner}` : ""}</span>
                      <span className="dur-bar" style={{ width: `${maxRallyS > 0 ? (durS / maxRallyS) * 100 : 0}%` }} />
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="empty-note">Video only &mdash; no rally data for this clip.</div>
            )}
          </div>

          {/* standalone minimap (tools/publish_media.py's ball_path.json): unlike the baked
              --debug overlay (tools/ball3d_video.py's MiniTop), this is click-to-seek and doesn't
              need the video re-rendered to show up. */}
          {selected && (
            <div className="panel">
              <div className="panel-head">
                <h2>Court</h2>
                <label className="toggle">
                  <input type="checkbox" checked={showPlayers} onChange={(e) => setShowPlayers(e.target.checked)} />
                  Players
                </label>
              </div>
              <CourtMap touches={rallyTouches} ballPath={ballPath} playerPath={playerPath} fps={fps} currentFrame={currentFrame}
                activeTouchIdx={activeTouchIdx} onSeekTouch={seekToTouch} showPlayers={showPlayers} />
            </div>
          )}

          {/* "crucial moments": every touch in the selected rally, jumpable from either view (or
              with the N key). Height/speed come from the matching ball3d.json flight
              (tools/publish_media.py's _enrich_touches). Per-player jump height/serve speed are
              aggregate season-level numbers (core.stats), not per-touch, so they live in the
              Stats/Players panels below instead of here. */}
          <div className="panel">
            <h2>Moments</h2>
            {rallyTouches.length > 0 ? (
              <div className="moments-list">
                {rallyTouches.map((t, i) => (
                  <button
                    key={i}
                    className={`moment-row${activeTouchIdx === i ? " on" : ""}`}
                    onClick={() => seekToTouch(t, i)}
                  >
                    <span className={`idx kind-${t.kind}`}>{t.kind}{t.toucher?.number != null ? ` #${t.toucher.number}` : ""}</span>
                    <span className="meta">
                      {t.xyz?.[2] != null ? `${t.xyz[2].toFixed(2)}m` : "\u2013"}
                      {t.speed_mps != null ? ` \u00b7 ${t.speed_mps.toFixed(1)} m/s` : ""}
                      {t.peak_height_m != null ? ` \u00b7 apex ${t.peak_height_m.toFixed(2)}m` : ""}
                    </span>
                  </button>
                ))}
              </div>
            ) : (
              <div className="empty-note">No touches recorded for this rally.</div>
            )}
          </div>

          {stats && (
            <div className="panel">
              <h2>Stats</h2>
              <div className="stats-grid">
                {["near", "far"].map((side) => {
                  const t = stats.teams?.[side];
                  if (!t) return null;
                  return (
                    <div className={`side ${side}`} key={side}>
                      <h3>{side}</h3>
                      <div className="stat-line"><span className="k">Serves</span><span className="v">{fmt(t.serves)}</span></div>
                      <div className="stat-line"><span className="k">Receptions</span><span className="v">{fmt(t.receptions)}</span></div>
                      <div className="stat-line"><span className="k">Sets</span><span className="v">{fmt(t.sets?.n)}</span></div>
                      <div className="stat-line"><span className="k">Kills / attempts</span><span className="v">{fmt(t.attack?.kills)}/{fmt(t.attack?.attempts)}</span></div>
                      <div className="stat-line"><span className="k">Attack eff.</span><span className="v">{fmt(t.attack?.efficiency)}</span></div>
                      <div className="stat-line"><span className="k">Blocks</span><span className="v">{fmt(t.blocks)}</span></div>
                      <div className="stat-line"><span className="k">Digs</span><span className="v">{fmt(t.digs)}</span></div>
                      <div className="zone-heatmap-title">Receiving by zone, facing the net</div>
                      <ZoneHeatmap side={side} byZone={t.reception_by_zone} />
                    </div>
                  );
                })}
              </div>
              <div className="stat-line"><span className="k">Rallies w/ winner</span><span className="v">{fmt(stats.rallies_with_winner)}/{fmt(stats.rallies)}</span></div>
              <div className="stat-line"><span className="k">Side-out</span><span className="v">{fmt(stats.side_out)}</span></div>
            </div>
          )}
          {stats && <PlayerStats players={stats.players} />}
        </div>
      </div>
    </div>
  );
}
