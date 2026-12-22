import { reverseLearning } from 'taskforce-model-foundry';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const profiles = {
  scene: {
    instructions: '给出一个道具，补写一句用动作暗示告别的舞台提示。',
    dimensions: ['动作暗示'],
    examples: ['她把车票留在桌上，没回头。', '她把钥匙留在桌上，没回头。'],
    prompts: ['围巾', '戒指', '怀表', '雨伞'],
    rule: '放下道具并离开',
    render: x => '她把' + x + '留在桌上，没回头。',
  },
  arithmetic: {
    instructions: '按样本规律补出数列下一项。',
    dimensions: ['数值正确'],
    examples: ['1→3', '2→5'],
    prompts: ['4→', '5→', '6→', '7→'],
    rule: '乘二加一',
    render: x => String(2 * parseInt(x) + 1),
  },
};

// Deliberately scripted adapters for exercising protocol, not measuring learning.
export function fixture(domain, dir) {
  const { instructions, dimensions, examples, prompts, rule, render } = profiles[domain];
  const rows = [...examples, ...prompts].map((text, i) => ({
    work: domain + i, text, split: ['learn','learn','dev','dev','holdout','transfer'][i],
    license: 'CC0-1.0', classification: 'public', train: i !== 4,
    ...(i === 4 ? { answer: render(text) } : {}),
  }));
  const model = { id: domain + '-mock-1', run(q) {
    switch (q.stage) {
      case 'analyze': return [q.text.slice(0, 1), q.text.slice(1)];
      case 'infer': return { claim: rule, quote: q.parts[1], prediction: render(prompts[0]) };
      case 'distill': return [{ rule: '粗略：' + rule, support: [0, 1] }];
      case 'refine': return [q.feedback ? '反例' : rule];
      case 'transfer': return q.rules[0] === rule ? render(q.prompt) :
        q.rules.length ? '？' : q.prompt;
    }
  } };
  const judge = { id: domain + '-oracle-1', run({ items }) {
    return items.flatMap(({ prompt, answers }) => answers.map(({ token, text }) =>
      ({ token, values: [Number(text === render(prompt)) * 2] })));
  } };
  return { dir, profile: { id: domain, instructions, dimensions }, rows, model, judge };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  for (const domain of Object.keys(profiles)) {
    const { calls, verified, sft, dpo } = await reverseLearning(fixture(domain, join(process.argv[2], domain)));
    console.log(JSON.stringify({ domain, calls, verified, sft, dpo }));
  }
}
