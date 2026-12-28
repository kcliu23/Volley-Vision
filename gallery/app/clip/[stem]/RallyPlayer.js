"use client";

import { useEffect, useRef, useState } from "react";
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

export default function RallyPlayer({ stem, fps, videoUrl, viewerUrl, rallies, touches, stats }) {
  const videoRef = useRef(null);
  const iframeRef = useRef(null);
  const fsRef = useRef(null); // fullscreen target: stage + strip + transport, so the bar comes along
  const rallyEndRef = useRef(null);
  const pendingSeekRef = useRef(null); // a 3D->video switch can't set currentTime until the <video> remounts
  // kept in sync with state by the effect near the bottom, so the keydown effect (mounted once)
  // always reads the live value instead of whatever it closed over at mount.
  const viewRef = useRef("video");
  const rallyTouchesRef = useRef([]);
  const currentFrameRef = useRef(0);

  const [selectedIdx, setSelectedIdx] = useState(null);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [paused, setPaused] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [view, setView] = useState("video"); // "video" | "3d"
  const [viewerFrame, setViewerFrame] = useState(0);

  // only for a *warm* iframe (already mounted): postMessage seeks it without touching `src`,
  // so it never reloads - that reload-on-every-frame was why 3D playback kept stopping mid-play
  // (the live-position broadcast used to also set viewerFrame, which is baked into the src URL).
  function seekViewer(frame) {
    setCurrentTime(frame / fps);
    iframeRef.current?.contentWindow?.postMessage({ type: "vv3d-seek", frame }, "*");
  }

  function seekToTouch(t) {
    // set optimistically, ahead of the real video/iframe confirming the seek - otherwise two
    // rapid "n" presses both read the pre-seek position and jump to the same moment twice.
    currentFrameRef.current = t.frame;
    if (viewRef.current === "3d") { seekViewer(t.frame); return; }
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    v.currentTime = t.time_s;
  }

  function jumpToNextMoment() {
    const touches = rallyTouchesRef.current;
    if (!touches.length) return;
    const next = touches.find((t) => t.frame > currentFrameRef.current) || touches[0];
    seekToTouch(next);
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
    rallyEndRef.current = r.f1 / fps + POST_S;
    if (viewRef.current === "3d") { seekViewer(r.f0); return; }
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = Math.max(0, r.f0 / fps - PRE_S);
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
    rallyEndRef.current = r.f1 / fps + POST_S;
    const onLoaded = () => { v.currentTime = Math.max(0, r.f0 / fps - PRE_S); };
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
        v.pause();
        rallyEndRef.current = null;
      }
    };
    const onPlay = () => setPaused(false);
    const onPause = () => setPaused(true);
    v.addEventListener("timeupdate", onTimeUpdate);
    v.addEventListener("play", onPlay);
    v.addEventListener("pause", onPause);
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
    }
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, [fps]);

  // mounted once (deps never change) - every handler it calls reads live refs, not closed-over
  // state, so it stays correct without having to re-subscribe on every play/seek/view change.
  useEffect(() => {
    function onKey(e) {
      if (e.key === "n" || e.key === "N") { e.preventDefault(); jumpToNextMoment(); return; }
      if (e.key === "f" || e.key === "F") { e.preventDefault(); toggleFullscreen(); return; }
      if (e.key === " ") { e.preventDefault(); togglePlay(); return; }
      if (e.key === ",") { e.preventDefault(); stepFrame(-1); return; }
      if (e.key === ".") { e.preventDefault(); stepFrame(1); return; }
      if (e.key === "ArrowLeft") { e.preventDefault(); jumpSeconds(-5); return; }
      if (e.key === "ArrowRight") { e.preventDefault(); jumpSeconds(5); return; }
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
  const playheadPct = selected && span > 0
    ? Math.min(100, Math.max(0, ((currentTime - windowStart) / span) * 100))
    : null;
  const currentFrame = Math.round(currentTime * fps);
  let activeTouchIdx = -1;
  rallyTouches.forEach((t, i) => { if (t.frame <= currentFrame) activeTouchIdx = i; });

  useEffect(() => {
    viewRef.current = view;
    rallyTouchesRef.current = rallyTouches;
    currentFrameRef.current = currentFrame;
  });

  return (
    <div className="wrap">
      <header>
        <Link href="/" className="nav-back">&larr; Gallery</Link>
        <h1>{stem} <span>/ rally player</span></h1>
      </header>

      <div className="layout">
        <div className="main-col" ref={fsRef}>
          <div className="stage">
            {view === "video" ? (
              <video ref={videoRef} src={videoUrl} preload="metadata" />
            ) : (
              <iframe
                ref={iframeRef}
                src={viewerFrame ? `${viewerUrl}?frame=${viewerFrame}` : viewerUrl}
                title="3D render"
              />
            )}
            <button className="fs-btn" onClick={toggleFullscreen} aria-label="Fullscreen" title="Fullscreen">
              <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M8 3H5a2 2 0 0 0-2 2v3M16 3h3a2 2 0 0 1 2 2v3M8 21H5a2 2 0 0 1-2-2v-3M16 21h3a2 2 0 0 0 2-2v-3" />
              </svg>
            </button>
          </div>

          {selected && (
            rallyTouches.length > 0 ? (
              <div className="strip">
                {playheadPct != null && <div className="playhead" style={{ left: `${playheadPct}%` }} />}
                {rallyTouches.map((t, i) => {
                  const pct = Math.min(100, Math.max(0, ((t.time_s - windowStart) / span) * 100));
                  return (
                    <button key={i} className={`mark kind-${t.kind}`} style={{ left: `${pct}%` }} title={t.kind} onClick={() => seekToTouch(t)} />
                  );
                })}
              </div>
            ) : (
              <div className="strip"><span className="empty">No touches recorded for this rally</span></div>
            )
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
                {rallies.map((r, i) => (
                  <button
                    key={i}
                    className={`rally-row${selectedIdx === i ? " on" : ""}`}
                    onClick={() => playRally(i)}
                  >
                    <span className="idx">#{i + 1}</span>
                    <span className="meta">{r.end}{r.winner != null ? ` \u00b7 won by ${r.winner}` : ""}</span>
                  </button>
                ))}
              </div>
            ) : (
              <div className="empty-note">Video only &mdash; no rally data for this clip.</div>
            )}
          </div>

          {/* "crucial moments": every touch in the selected rally, jumpable from either view (or
              with the N key). Height/speed come from the matching ball3d.json flight
              (tools/publish_media.py's _enrich_touches) - the only per-touch numbers the pipeline
              computes; no per-player jump height exists yet. */}
          <div className="panel">
            <h2>Moments</h2>
            {rallyTouches.length > 0 ? (
              <div className="moments-list">
                {rallyTouches.map((t, i) => (
                  <button
                    key={i}
                    className={`moment-row${activeTouchIdx === i ? " on" : ""}`}
                    onClick={() => seekToTouch(t)}
                  >
                    <span className={`idx kind-${t.kind}`}>{t.kind}{t.toucher?.number != null ? ` #${t.toucher.number}` : ""}</span>
                    <span className="meta">
                      {t.xyz?.[2] != null ? `${t.xyz[2].toFixed(2)}m` : "\u2013"}
                      {t.speed_mps != null ? ` \u00b7 ${t.speed_mps.toFixed(1)} m/s` : ""}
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
                    </div>
                  );
                })}
              </div>
              <div className="stat-line"><span className="k">Rallies w/ winner</span><span className="v">{fmt(stats.rallies_with_winner)}/{fmt(stats.rallies)}</span></div>
              <div className="stat-line"><span className="k">Side-out</span><span className="v">{fmt(stats.side_out)}</span></div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
