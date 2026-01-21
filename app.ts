import { generateText, JSONValue, LanguageModel, ModelMessage, stepCountIs, streamText, tool, wrapLanguageModel } from 'ai';
import { z } from 'zod';
import { createAnthropic } from "@ai-sdk/anthropic";
import { devToolsMiddleware } from '@ai-sdk/devtools';
import 'dotenv/config';

const apiKey = process.env.ANTHROPIC_API_KEY;
if (!apiKey) {
  throw new Error('Missing ANTHROPIC_API_KEY in environment. Add it to a .env file.');
}

const anthropic = createAnthropic({ apiKey });

const model = wrapLanguageModel({
  model: anthropic("claude-sonnet-4-5"),
  middleware: devToolsMiddleware(),
});

// Calculator agent: tools `add` and `multiply` and a prompt to compute
const result = await streamText ({
  model,
  messages: [
    { role: 'system' as const, content: 'You are a calculator agent. Use the provided tools to compute results precisely.' },
    { role: 'user' as const, content: 'add 500 to 10 and then multiply the answer with 2' },
  ],
  prepareStep: ({ messages, model }) => ({
    messages: addCacheControlToMessages({ messages, model }),
  }),
    stopWhen: stepCountIs(50),

  tools: {
    add: tool({
      description: 'Add two numbers x and y',
      inputSchema: z.object({ x: z.number(), y: z.number() }),
      execute: async ({ x, y }) => {
        console.log('Executing add tool with', x, y);
        const sum = x + y;
        return `${sum}`;
      },
    }),
    multiply: tool({
      description: 'Multiply two numbers x and y',
      inputSchema: z.object({ x: z.number(), y: z.number() }),
      execute: async ({ x, y }) => {
        console.log('Executing multiply tool with', x, y);
        const prod = x * y;
        return `${prod}`;
      },
    }),
  },
});

for await (const textPart of result.textStream) {
  console.log(textPart);
}

export function addCacheControlToMessages({
  messages,
  model,
  providerOptions = {
    anthropic: { cacheControl: { type: 'ephemeral' } },
  },
}: {
  messages: ModelMessage[];
  model: LanguageModel;
  providerOptions?: Record<string, Record<string, JSONValue>>;
}): ModelMessage[] {
  if (messages.length === 0) return messages;
  return messages.map((message, index) => {
    if (index === messages.length - 1) {
      return {
        ...message,
        providerOptions: {
          ...message.providerOptions,
          ...providerOptions,
        },
      };
    }
    return message;
  });
}
