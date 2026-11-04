import { readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const CONFIG_PATH = "/home/toxic/.tau/agent/config.yml";
const STATE_PATH = join(__dirname, "model-stats.json");
const POLL_INTERVAL_MS = 6 * 60 * 1000; // 6 minutes

interface ModelStats {
  successRate: number;
  p50LatencyMs: number;
  p95LatencyMs: number;
  contextUtilization: number;
  errorDistribution: Record<string, number>;
  tokenEfficiency: number;
  lastPolled: string;
}

interface ModelEndpoint {
  provider: string;
  model: string;
  baseUrl: string;
  apiKey?: string;
}

// Known providers and their base URLs
const PROVIDER_BASE_URLS: Record<string, string> = {
  freeinference: "http://127.0.0.1:25109/freeinference",
  openrouter: "https://openrouter.ai/api/v1",
  nvidia: "https://integrate.api.nvidia.com/v1",
  google: "http://127.0.0.1:25109/gemini-eap-interactions",
  github: "https://models.github.ai/inference",
};

// Load config using YAML
function loadConfig(): any {
  try {
    const { parse } = await import("yaml");
    const content = await readFile(CONFIG_PATH, "utf-8");
    return parse(content);
  } catch {
    return {};
  }
}

function saveConfig(config: any): void {
  try {
    const { stringify } = await import("yaml");
    const content = stringify(config);
    await writeFile(CONFIG_PATH + ".tmp", content, "utf-8");
    // Rename is not available in all environments, use mv
    const { execSync } = await import("child_process");
    execSync(`mv ${CONFIG_PATH}.tmp ${CONFIG_PATH}`);
  } catch {
    // Fallback: just write
    try {
      await writeFile(CONFIG_PATH, JSON.stringify(config, null, 2));
    } catch {}
  }
}

interface ModelStatsMap {
  [key: string]: ModelStats;
}

function loadState(): ModelStatsMap {
  try {
    const { readFile } = await import("node:fs");
    const content = readFile(STATE_PATH, "utf-8");
    return JSON.parse(content);
  } catch {
    return {};
  }
}

function saveState(state: ModelStatsMap): void {
  try {
    const { writeFile } = await import("node:fs");
    writeFile(STATE_PATH + ".tmp", JSON.stringify(state, null, 2), "utf-8");
    const { execSync } = await import("child_process");
    execSync(`mv ${STATE_PATH}.tmp ${STATE_PATH}`);
  } catch {
    try {
      const { writeFile } = await import("node:fs");
      writeFile(STATE_PATH, JSON.stringify(state, null, 2));
    } catch {}
  }
}

async function measureLatency(model: string, provider: string): Promise<{ latencyMs: number; success: boolean; contextTokens?: number; outputTokens?: number }> {
  const baseUrl = PROVIDER_BASE_URLS[provider];
  if (!baseUrl) return { latencyMs: 999999, success: false };

  const apiKey = process.env[`${provider.toUpperCase()}_API_KEY`];
  const start = performance.now();
  
  let contextTokens = 0;
  let outputTokens = 0;
  let success = false;

  try {
    const response = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(apiKey && { "Authorization": `Bearer ${apiKey}` }),
      },
      body: JSON.stringify({
        model,
        messages: [{ role: "user", content: "ping" }],
        max_tokens: 1,
      }),
      signal: AbortSignal.timeout(10000),
    });

    const latencyMs = performance.now() - start;
    success = response.ok;

    if (success) {
      const data = await response.json();
      // Estimate context/output tokens from response metadata if available
      if (data.usage) {
        contextTokens = data.usage.prompt_tokens || 0;
        outputTokens = data.usage.completion_tokens || 0;
      }
    }
  } catch {
    // Ignore failed attempts
  }

  return { latencyMs, success, contextTokens, outputTokens };
}

function extractModelsFromConfig(config: any): ModelEndpoint[] {
  const models: ModelEndpoint[] = [];

  // From modelRoles
  if (config.modelRoles) {
    for (const [role, modelStr] of Object.entries(config.modelRoles)) {
      if (typeof modelStr === "string" && modelStr.includes("/")) {
        const [provider, ...rest] = modelStr.split("/");
        models.push({ provider, model: rest.join("/"), baseUrl: PROVIDER_BASE_URLS[provider] || "" });
      }
    }
  }

  // From retry.fallbackChains
  if (config.retry?.fallbackChains) {
    for (const chain of Object.values(config.retry.fallbackChains)) {
      if (Array.isArray(chain)) {
        for (const modelStr of chain) {
          if (typeof modelStr === "string" && modelStr.includes("/")) {
            const [provider, ...rest] = modelStr.split("/");
            models.push({ provider, model: rest.join("/"), baseUrl: PROVIDER_BASE_URLS[provider] || "" });
          }
        }
      }
    }
  }

  // Deduplicate
  const seen = new Set<string>();
  return models.filter(m => {
    const key = `${m.provider}/${m.model}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function computeScore(stats: ModelStats): number {
  // Weighted combination of metrics
  const w1 = 0.4; // success rate
  const w2 = 0.3; // latency (inverse, normalized)
  const w3 = 0.2; // context utilization
  const w4 = 0.1; // token efficiency

  const maxLatency = 999999;
  const normalizedLatency = 1 - Math.min(stats.p50LatencyMs / maxLatency, 1);

  return w1 * stats.successRate + 
         w2 * normalizedLatency + 
         w3 * stats.contextUtilization + 
         w4 * stats.tokenEfficiency;
}

function reorderChainsByScore(config: any, state: ModelStatsMap): any {
  if (!config.retry?.fallbackChains) return config;

  for (const [chainName, chain] of Object.entries(config.retry.fallbackChains)) {
    if (!Array.isArray(chain)) continue;

    const reordered = [...chain].sort((a, b) => {
      if (typeof a !== "string" || typeof b !== "string") return 0;
      const scoreA = state[a] ? computeScore(state[a]) : 0;
      const scoreB = state[b] ? computeScore(state[b]) : 0;
      return scoreB - scoreA; // Descending: higher score first
    });

    config.retry.fallbackChains[chainName] = reordered;
  }

  return config;
}

async function pollCycle(): Promise<void> {
  console.log(`[${new Date().toISOString()}] Starting model stats poll cycle...`);

  const config = loadConfig();
  const models = extractModelsFromConfig(config);
  const state = loadState();

  console.log(`Collecting stats for ${models.length} models...`);

  for (const model of models) {
    console.log(`  Collecting stats for ${model.provider}/${model.model}...`);
    const result = await measureLatency(model.model, model.provider);

    const key = `${model.provider}/${model.model}`;
    if (!state[key]) state[key] = {
      successRate: 0,
      p50LatencyMs: 999999,
      p95LatencyMs: 999999,
      contextUtilization: 0,
      errorDistribution: {},
      tokenEfficiency: 0,
      lastPolled: new Date().toISOString(),
    };

    const stats = state[key];
    
    // Update success rate (simple moving average)
    const oldRate = stats.successRate;
    stats.successRate = (oldRate * 0.8) + (result.success ? 0.2 : 0.2 * 0.2); // weighted
    
    // Update latency (sliding window)
    const oldP50 = stats.p50LatencyMs;
    stats.p50LatencyMs = Math.min(oldP50 * 0.7, result.latencyMs);
    stats.p95LatencyMs = Math.min(stats.p95LatencyMs || 999999, result.latencyMs * 2);
    
    // Update context utilization
    if (result.contextTokens !== undefined) {
      const maxCtx = 1000000; // approximate max
      stats.contextUtilization = Math.min((result.contextTokens / maxCtx) * 100, 100);
    }
    
    // Update error distribution
    if (!result.success) {
      stats.errorDistribution[response?.status?.toString() || "unknown"] = (stats.errorDistribution[response?.status?.toString() || "unknown"] || 0) + 1;
    }
    
    // Update token efficiency
    if (result.outputTokens && result.contextTokens) {
      stats.tokenEfficiency = result.outputTokens / Math.max(result.contextTokens, 1);
    }

    stats.lastPolled = new Date().toISOString();

    console.log(`    success: ${result.success}, latency: ${result.latencyMs}ms, ctx: ${result.contextTokens?.toString().padStart(3)}/max, eff: ${stats.tokenEfficiency?.toFixed(2)}`);
  }

  // Sort config chains by model scores
  const updatedConfig = reorderChainsByScore(config, state);
  saveConfig(updatedConfig);
  saveState(state);

  console.log(`[${new Date().toISOString()}] Poll cycle complete. Config updated.`);
}

async function main(): Promise<void> {
  console.log("Starting model statistics collector...");

  // Initial poll
  await pollCycle();

  // Schedule recurring polls
  setInterval(pollCycle, POLL_INTERVAL_MS);

  console.log(`Polling every ${POLL_INTERVAL_MS / 1000 / 60} minutes.`);
}

main().catch(console.error);