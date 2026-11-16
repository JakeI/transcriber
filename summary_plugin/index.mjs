import { Plugin } from "@opencode/plugin"
import { readFile } from "node:fs/promises"
import { validateDraft } from "./bridge.mjs"

export default Plugin.define({
  id: "transcriber-summary-validation",
  async setup(ctx) {
    // Written by the trusted Python caller, never supplied by the model.
    const runtime = JSON.parse(await readFile(new URL("./runtime.json", import.meta.url), "utf8"))
    await ctx.tool.transform((editor) => {
      editor.add({
        name: "transcriber_validate_summary",
        description: "Syntax-check your complete draft meeting summary before returning it. "
          + "Supply markdown text, not a filename. Returns valid plus precise errors and repair hints. "
          + "Checks structure, not factual accuracy; reads no vault files and writes nothing.",
        input: {
          type: "object",
          properties: { text: { type: "string", description: "The entire proposed summary output." } },
          required: ["text"],
          additionalProperties: false,
        },
        options: { codemode: false },
        execute: async ({ text }, context) => {
          await ctx.permission.assert({
            sessionID: context.sessionID,
            agent: context.agent,
            source: { type: "tool", messageID: context.messageID, id: context.id },
            action: "transcriber_validate_summary",
            resources: ["*"],
          })
          return { content: JSON.stringify(await validateDraft(runtime, text, context.signal)) }
        },
      })
    })
  },
})
