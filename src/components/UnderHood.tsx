import { key, type Results } from '../useRun.ts';
import { METHODS } from '../useRun.ts';
import { NAMES, PAPER_NAMES } from '../names.ts';

const PY = `# uherding.py, select_samples (RBC Borealis)
updated = kernel_all - max_embedding
updated[updated < 0] = 0.
score = (uncertainties * updated).mean(dim=-1)
score[inner_lSet] = -np.inf
selected_index = torch.argmax(score)
max_embedding = updated[selected_index] + max_embedding`;

const TS = `// src/lib/al.ts, herdingSelect (this port)
const score = (i) => {
  let sc = 0;
  for (let j = 0; j < n; j++) {
    const g = K[i*n + j] - covered[j];
    if (g > 0) sc += u[j] * g;
  }
  return sc / n;
};  // pick the max; covered[j] = max(covered[j], K[pick, j])`;

export function UnderHood({ results, ms }: { results: Results; ms: number | null }) {
  const uh = results[key('uherding')] ?? [];
  return (
    <div className="hood">
      <details>
        <summary>What's real and what's made up</summary>
        <ul>
          <li><b>Real:</b> the picking method, ported from RBC Borealis's code for <a href="https://arxiv.org/abs/2412.20644">Uncertainty Herding</a> (Bae, Sutherland and Oliveira, ICLR 2025) with the settings its README runs. The digits are real handwriting from <a href="http://yann.lecun.com/exdb/mnist/">MNIST</a>: 2,000 from its training set are the pile to label, 1,000 from its test set are the new digits every reader is scored on.</li>
          <li><b>Computed here:</b> every score and every pick on this page. Your browser ran all {METHODS.length} pickers, 10 to 200 labels, on load{ms ? ` (${(ms / 1000).toFixed(1)} s on this device)` : ''}. Random and Most unsure first are averaged over 3 draws in the misread counts and the chart; the cheque's reads and tally, the picks, the red digits and the drawing pad use the first draw. The cheque stack is the first 996 test digits, six to a cheque.</li>
          <li><b>Made up:</b> the cheque, payee and bank. This isn't RBC data, and RBC Borealis didn't ask for this demo and isn't involved.</li>
          <li><b>Smaller than the paper:</b> the paper reads features from a self-supervised network (SimCLR) and runs on sets like CIFAR-10. Here the features are the top 50 PCA directions of the pixels (83% of the variance), and the reader is a linear classifier, so the counts are this setup's, not the paper's.</li>
        </ul>
      </details>
      <details>
        <summary>Same first 50 picks as Borealis's own code</summary>
        <p>I ran their <code>herding.py</code> and <code>uherding.py</code> (commit 75299cd, PyTorch on CPU) on the inputs this page uses: Spread out's first 10 picks, then Uncertainty Herding's next 40. All 50 picks came out identical, with the same temperature each round and the same radius to five decimals. Their classifier is swapped for one that hands back this page's reader scores, and the candidates go in a fixed order (their code shuffles them by default, which only matters on an exact tie), so this checks the picking and the temperature search, not their training. <a href="https://github.com/PohTeyToe/rbc-borealis-demo/blob/main/parity/RESULT.txt">Result</a>, <a href="https://github.com/PohTeyToe/rbc-borealis-demo/blob/main/parity/check_parity.py">script</a>.</p>
        <p>Their loop builds a 2,000 by 2,000 matrix for every pick. The port keeps one row of coverage and only rescores the leader, since a digit's score can only fall as coverage grows. Same picks (<a href="https://github.com/PohTeyToe/rbc-borealis-demo/blob/main/scripts/check-greedy.ts">test</a>), and the whole run fits in a browser tab.</p>
        <div className="code2">
          <pre>{PY}</pre>
          <pre>{TS}</pre>
        </div>
      </details>
      <details>
        <summary>What each picker is, and Uncertainty Herding's settings per round</summary>
        <ul>
          {METHODS.map((m) => <li key={m}><b>{NAMES[m]}</b> is {PAPER_NAMES[m]} in the paper.</li>)}
        </ul>
        <p className="small">With no labels yet, Uncertainty Herding has no uncertainty to weigh, so its first 10 picks are Spread out's (as in their code). After that, each round it trains the reader, scales its confidence by a temperature fitted on 30% of the labels, and sets the kernel radius to the closest pair of labelled digits.</p>
        <div className="rounds">
          {uh.map((r, i) => (
            <span key={i} className="round-chip"><b>{(i + 1) * 10}</b> {i === 0 ? 'no labels yet · radius 1.00' : `temp ${r.temp.toFixed(1)} · radius ${r.delta.toFixed(2)}`}</span>
          ))}
        </div>
      </details>
      <details>
        <summary>Code, paper and licence</summary>
        <ul>
          <li>Paper: <a href="https://arxiv.org/abs/2412.20644">arxiv.org/abs/2412.20644</a>. Code: <a href="https://github.com/BorealisAI/uherding">github.com/BorealisAI/uherding</a> (CC BY-NC-SA 4.0).</li>
          <li>This demo: <a href="https://github.com/PohTeyToe/rbc-borealis-demo">github.com/PohTeyToe/rbc-borealis-demo</a>. The port in <code>src/lib/al.ts</code> is shared under the same licence as their code.</li>
          <li>MNIST: Yann LeCun, Corinna Cortes and Christopher J. C. Burges, CC BY-SA 3.0.</li>
        </ul>
      </details>
    </div>
  );
}
