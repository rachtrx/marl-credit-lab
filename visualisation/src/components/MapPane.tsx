import { useLayoutEffect, useRef, useState } from "react";
import type { Replay } from "../types";
import { AliceBobBoard } from "../renderers/AliceBobBoard";

export function MapPane({
  replay,
  cursor,
}: {
  replay: Replay;
  cursor: number;
}) {
  const stage = useRef<HTMLDivElement>(null);
  const [side, setSide] = useState(0);
  useLayoutEffect(() => {
    if (!stage.current) return;
    const observer = new ResizeObserver(([entry]) => {
      setSide(
        Math.max(
          0,
          Math.floor(
            Math.min(entry.contentRect.width, entry.contentRect.height) - 4,
          ),
        ),
      );
    });
    observer.observe(stage.current);
    return () => observer.disconnect();
  }, []);
  return (
    <section className="window map-pane">
      <div className="window-title">
        <span>Environment — Alice &amp; Bob</span>
        <span>
          State {cursor} / {replay.transitions.length}
        </span>
      </div>
      <div className="map-stage" ref={stage}>
        {side > 0 && replay.environment === "alice_bob" && (
          <div style={{ width: side, height: side }}>
            <AliceBobBoard frame={replay.frames[cursor]} />
          </div>
        )}
      </div>
      <div className="map-legend">
        <span>
          <i className="swatch alice" />
          Alice
        </span>
        <span>
          <i className="swatch bob" />
          Bob
        </span>
        <span>
          <i className="swatch door" />
          Door
        </span>
        <span>
          <i className="swatch key" />
          Key
        </span>
        <span>
          <i className="swatch treasure" />
          Treasure
        </span>
      </div>
    </section>
  );
}
