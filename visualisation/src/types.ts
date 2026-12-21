export type AgentEvidence = {
  name: string;
  scope: "agent_time";
  kind: string;
  units: string;
  channels: string[];
  values: number[][][]; // [time, agent, value]
  expected_sum: number | null;
};

export type TeamEvidence = {
  name: string;
  scope: "team_time";
  kind: string;
  units: string;
  channels: string[];
  values: number[][]; // [time, value]
  expected_sum: number | null;
};

export type Evidence = AgentEvidence | TeamEvidence;

export type Frame = {
  grid: number[][]; // [x][y]
  positions: number[][]; // [agent][x,y]
  keys_active: boolean[];
};

export type Transition = {
  actions: number[];
  events: string[];
  event_codes: number[];
  team_reward: number;
  terminated: boolean;
  truncated: boolean;
};

export type Replay = {
  schema_version: 1;
  id: string;
  title: string;
  environment: string;
  agents: string[];
  frame_axes: string;
  action_names: string[];
  frames: Frame[];
  transitions: Transition[];
  evidence: Evidence[];
  team_return: number;
  reward_definition: string;
  provenance: Record<string, unknown>;
};

export type EpisodeIndex = {
  id: string;
  title: string;
  file: string;
  method: string;
  steps: number;
  team_return: number;
};
