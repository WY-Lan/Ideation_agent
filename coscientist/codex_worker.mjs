import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

function strictSchema(schema) {
  const normalized = {};
  for (const [key, value] of Object.entries(schema)) {
    if (key === "default") continue;
    if (key === "$defs" || key === "properties") {
      normalized[key] = Object.fromEntries(
        Object.entries(value).map(([name, child]) => [name, strictSchema(child)]),
      );
    } else if (key === "items") {
      normalized[key] = strictSchema(value);
    } else if (key === "anyOf") {
      normalized[key] = value.map(strictSchema);
    } else {
      normalized[key] = value;
    }
  }
  if (normalized.type === "object") {
    normalized.required = Object.keys(normalized.properties);
  }
  return normalized;
}

try {
  const { Codex } = await import("@openai/codex-sdk");
  const input = JSON.parse(readFileSync(0, "utf8"));
  const workspace = process.cwd();
  const codexHome = join(workspace, ".codex");
  mkdirSync(codexHome);
  const codex = new Codex({
    env: { ...process.env, CODEX_HOME: codexHome },
    config: {
      model_provider: "aihubmix",
      model_providers: {
        aihubmix: {
          name: "AIHubMix",
          base_url: input.base_url,
          wire_api: "responses",
          env_key: "AIHUBMIX_API_KEY",
        },
      },
      developer_instructions: input.system_prompt,
      features: {
        shell_tool: false,
        shell_snapshot: false,
        view_image: false,
        multi_agent: false,
        plugins: false,
        hooks: false,
      },
    },
  });
  const thread = codex.startThread({
    model: input.model,
    workingDirectory: workspace,
    skipGitRepoCheck: true,
    sandboxMode: "read-only",
    approvalPolicy: "never",
    webSearchMode: "disabled",
    networkAccessEnabled: false,
  });
  const turn = await thread.run(input.prompt, { outputSchema: strictSchema(input.schema) });
  if (!turn.finalResponse) {
    throw new Error("Empty response");
  }
  console.log(JSON.stringify({ response: turn.finalResponse }));
} catch (error) {
  const message = error.code === "ERR_MODULE_NOT_FOUND"
    ? "Codex SDK is missing. Run npm ci in the project directory."
    : "Codex SDK turn failed. Check the API key, endpoint, and model availability.";
  console.log(JSON.stringify({ error: message }));
  process.exitCode = 1;
}
