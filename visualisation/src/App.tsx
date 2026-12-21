import { useEffect, useRef, useState } from "react";
import { loadIndex, loadReplay } from "./data";
import type { EpisodeIndex, Replay } from "./types";
import { CreditTimeline } from "./components/CreditTimeline";
import { EpisodePane } from "./components/EpisodePane";
import { MapPane } from "./components/MapPane";
import { Splitter } from "./components/Splitter";
import { StepDetails } from "./components/StepDetails";
import { Toolbar } from "./components/Toolbar";
import { TransitionTable } from "./components/TransitionTable";

const clamp = (value: number, min: number, max: number) =>
  Math.max(min, Math.min(max, value));

export default function App() {
  const [index, setIndex] = useState<EpisodeIndex[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [replay, setReplay] = useState<Replay | null>(null);
  const [error, setError] = useState("");
  const [cursor, setCursor] = useState(0);
  const [seriesIndex, setSeriesIndex] = useState(0);
  const [channel, setChannel] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [navWidth, setNavWidth] = useState(184);
  const [mapShare, setMapShare] = useState(0.52);
  const [timelineHeight, setTimelineHeight] = useState(210);
  const workspaceRef = useRef<HTMLDivElement>(null);
  const upperRef = useRef<HTMLDivElement>(null);
  const workareaRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    loadIndex()
      .then((items) => {
        setIndex(items);
        setSelectedId(items[0].id);
      })
      .catch((cause) => setError(String(cause)));
  }, []);

  useEffect(() => {
    const item = index.find((entry) => entry.id === selectedId);
    if (!item) return;
    const controller = new AbortController();
    setReplay(null);
    setError("");
    setCursor(0);
    setSeriesIndex(0);
    setChannel(0);
    setPlaying(false);
    loadReplay(item, controller.signal)
      .then(setReplay)
      .catch((cause) => {
        if (!controller.signal.aborted) setError(String(cause));
      });
    return () => controller.abort();
  }, [index, selectedId]);

  useEffect(() => {
    if (!replay) return;
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (
        ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName) ||
        target.closest('[role="separator"]')
      )
        return;
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        setPlaying(false);
        setCursor((value) =>
          clamp(
            value + (event.key === "ArrowRight" ? 1 : -1),
            0,
            replay.transitions.length,
          ),
        );
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [replay]);

  useEffect(() => {
    if (!playing || !replay) return;
    const timer = window.setInterval(
      () =>
        setCursor((value) => {
          if (value >= replay.transitions.length) {
            setPlaying(false);
            return value;
          }
          return value + 1;
        }),
      550,
    );
    return () => window.clearInterval(timer);
  }, [playing, replay]);

  const selectedSeries = replay?.evidence[seriesIndex];
  const steps = replay?.transitions.length ?? 0;
  const selectedItem = index.find((item) => item.id === selectedId);
  function move(value: number) {
    setPlaying(false);
    setCursor(clamp(value, 0, steps));
  }
  function resizeNav(clientX: number) {
    const rect = workspaceRef.current?.getBoundingClientRect();
    if (rect)
      setNavWidth(
        clamp(clientX - rect.left, 140, Math.max(140, rect.width - 540)),
      );
  }
  function resizeMap(clientX: number) {
    const rect = upperRef.current?.getBoundingClientRect();
    if (rect)
      setMapShare(clamp((clientX - rect.left) / rect.width, 0.28, 0.72));
  }
  function resizeTimeline(clientY: number) {
    const rect = workareaRef.current?.getBoundingClientRect();
    if (rect)
      setTimelineHeight(
        clamp(rect.bottom - clientY, 125, Math.max(125, rect.height - 220)),
      );
  }

  return (
    <main className="app-shell">
      <div className="menu-strip">
        <strong>Credit Replay</strong>
        <span>Research / Episode Viewer</span>
        <span className="menu-spacer" />
        <span>{index.length} episodes</span>
        {selectedItem && (
          <a href={`/data/${encodeURIComponent(selectedItem.file)}`} download>
            Download JSON
          </a>
        )}
      </div>
      {replay ? (
        <>
          <Toolbar
            items={index}
            selectedId={selectedId}
            replay={replay}
            seriesIndex={seriesIndex}
            channel={channel}
            cursor={cursor}
            playing={playing}
            onEpisode={setSelectedId}
            onSeries={(value) => {
              setSeriesIndex(value);
              setChannel(0);
            }}
            onChannel={setChannel}
            onCursor={move}
            onPlay={() => {
              if (cursor >= steps) setCursor(0);
              setPlaying(!playing);
            }}
          />
          <div
            className="workspace"
            ref={workspaceRef}
            style={{ gridTemplateColumns: `${navWidth}px 6px minmax(0, 1fr)` }}
          >
            <EpisodePane
              items={index}
              selectedId={selectedId}
              replay={replay}
              onSelect={setSelectedId}
            />
            <Splitter
              axis="x"
              label="Resize episode list"
              onPosition={resizeNav}
              onStep={(delta) =>
                setNavWidth((value) => clamp(value + delta, 140, 360))
              }
            />
            <div
              className="workarea"
              ref={workareaRef}
              style={{
                gridTemplateRows: `minmax(0, 1fr) 6px ${timelineHeight}px`,
              }}
            >
              <div
                className="upper-workspace"
                ref={upperRef}
                style={{
                  gridTemplateColumns: `${mapShare}fr 6px ${1 - mapShare}fr`,
                }}
              >
                <MapPane replay={replay} cursor={cursor} />
                <Splitter
                  axis="x"
                  label="Resize map and transition table"
                  onPosition={resizeMap}
                  onStep={(delta) =>
                    setMapShare((value) =>
                      clamp(
                        value + delta / (upperRef.current?.clientWidth || 600),
                        0.28,
                        0.72,
                      ),
                    )
                  }
                />
                <section className="window transition-pane">
                  <div className="window-title">
                    <span>Actions / Events / Credit</span>
                    <span>Click row to seek</span>
                  </div>
                  <StepDetails replay={replay} cursor={cursor} />
                  {selectedSeries && (
                    <TransitionTable
                      replay={replay}
                      series={selectedSeries}
                      channel={channel}
                      cursor={cursor}
                      onCursor={move}
                    />
                  )}
                </section>
              </div>
              <Splitter
                axis="y"
                label="Resize timeline and workspace"
                onPosition={resizeTimeline}
                onStep={(delta) =>
                  setTimelineHeight((value) =>
                    clamp(
                      value - delta,
                      125,
                      Math.max(
                        125,
                        (workareaRef.current?.clientHeight || 600) - 220,
                      ),
                    ),
                  )
                }
              />
              {selectedSeries && (
                <CreditTimeline
                  replay={replay}
                  series={selectedSeries}
                  channel={channel}
                  cursor={cursor}
                  onCursor={move}
                />
              )}
            </div>
          </div>
          <div className="status-strip">
            <span>{replay.reward_definition}</span>
            <span>
              Team return {replay.team_return.toFixed(1)} ·{" "}
              {selectedSeries?.kind}
            </span>
            <span>Model credit ≠ causal truth</span>
          </div>
        </>
      ) : (
        <div className="load-state">{error || "Loading episode…"}</div>
      )}
    </main>
  );
}
