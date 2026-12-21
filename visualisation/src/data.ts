import type { EpisodeIndex, Replay } from "./types";

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, { signal });
  if (!response.ok)
    throw new Error(`Could not load ${url} (${response.status})`);
  return response.json() as Promise<T>;
}

export async function loadIndex(): Promise<EpisodeIndex[]> {
  const index = await getJson<EpisodeIndex[]>("/data/index.json");
  if (!Array.isArray(index) || index.length === 0) {
    throw new Error(
      "No exported episodes found. Run the Python exporter first.",
    );
  }
  return index;
}

export async function loadReplay(
  item: EpisodeIndex,
  signal?: AbortSignal,
): Promise<Replay> {
  const replay = await getJson<Replay>(
    `/data/${encodeURIComponent(item.file)}`,
    signal,
  );
  const steps = replay.transitions.length;
  if (replay.schema_version !== 1 || replay.frames.length !== steps + 1) {
    throw new Error("Invalid replay: expected T+1 frames for T transitions.");
  }
  for (const series of replay.evidence) {
    if (series.values.length !== steps)
      throw new Error(`${series.name} has the wrong time axis.`);
    if (
      series.scope === "agent_time" &&
      series.values.some((row) => row.length !== replay.agents.length)
    ) {
      throw new Error(`${series.name} has the wrong agent axis.`);
    }
  }
  return replay;
}
