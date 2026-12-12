import { Component, computed, input, output } from '@angular/core';

type Segment = { text: string } | { cite: number };

/** Renders answer text with [n] markers turned into clickable citation chips. Text is never parsed as HTML. */
@Component({
  selector: 'app-answer',
  template: `
    <div class="answer">
      @for (seg of segments(); track $index) {
        @if ('cite' in seg) {
          <button class="cite" [class.unknown]="!known().has(seg.cite)" (click)="cite.emit(seg.cite)"
                  [attr.aria-label]="'Show source ' + seg.cite">{{ seg.cite }}</button>
        } @else {
          <span>{{ seg.text }}</span>
        }
      }
    </div>
  `,
  styles: `
    .answer { white-space: pre-wrap; line-height: 1.55; }
    .cite { font-size: 11px; padding: 0 6px; margin: 0 1px; border-radius: 9px; border: 1px solid var(--accent);
            background: var(--accent-soft); color: var(--accent); cursor: pointer; vertical-align: 2px; }
    .cite.unknown { opacity: .5; }
  `,
})
export class AnswerComponent {
  readonly text = input.required<string>();
  readonly sources = input<number[]>([]);
  readonly cite = output<number>();
  readonly known = computed(() => new Set(this.sources()));
  readonly segments = computed<Segment[]>(() => {
    const out: Segment[] = [];
    const re = /\[(\d{1,3})\]/g;
    let last = 0;
    const t = this.text();
    for (let m = re.exec(t); m; m = re.exec(t)) {
      if (m.index > last) out.push({ text: t.slice(last, m.index) });
      out.push({ cite: Number(m[1]) });
      last = m.index + m[0].length;
    }
    if (last < t.length) out.push({ text: t.slice(last) });
    return out;
  });
}
