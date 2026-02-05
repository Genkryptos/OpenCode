import { createOpenAI } from "@ai-sdk/openai"
import type { LanguageModelV2 } from "@ai-sdk/provider"

type Options = Parameters<typeof createOpenAI>[0] & {
  model?: string
  mode?: "responses" | "chat" | "language"
}

export class CustomLLM {
  private openai
  private model
  private mode

  constructor(options: Options = {}) {
    this.openai = createOpenAI(options)
    this.model = options.model
    this.mode = options.mode ?? "responses"
  }

  private id(id: string) {
    return this.model ?? id
  }

  languageModel(id: string): LanguageModelV2 {
    const key = this.id(id)
    if (this.mode === "chat" && this.openai.chat) return this.openai.chat(key)
    if (this.mode === "responses" && this.openai.responses) return this.openai.responses(key)
    if (this.openai.responses) return this.openai.responses(key)
    return this.openai.languageModel(key)
  }

  chat(id: string) {
    if (this.openai.chat) return this.openai.chat(this.id(id))
    return this.openai.languageModel(this.id(id))
  }

  responses(id: string) {
    if (this.openai.responses) return this.openai.responses(this.id(id))
    return this.openai.languageModel(this.id(id))
  }
}

export function createCustomLLM(options: Options = {}) {
  return new CustomLLM(options)
}
