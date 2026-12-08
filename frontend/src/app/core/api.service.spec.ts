import { provideHttpClient } from '@angular/common/http';
import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { ApiService } from './api.service';
import { ChatEvent } from './models';

describe('ApiService.chat', () => {
  it('parses server-sent events split across network chunks', async () => {
    const frames = [
      'event: meta\ndata: {"type":"meta","conversation_id":"c1","cached":null}\n\n',
      'event: delta\ndata: {"type":"del',
      'ta","text":"Hello [1]"}\n\nevent: done\ndata: {"type":"done","conversation_id":"c1","answer":"Hello [1]",',
      '"citations":[],"cached":null,"usage":{"input_tokens":1,"output_tokens":2,"cost_usd":0},"timings_ms":{}}\n\n',
    ];
    const body = new ReadableStream({
      start(c) {
        const enc = new TextEncoder();
        frames.forEach((f) => c.enqueue(enc.encode(f)));
        c.close();
      },
    });
    globalThis.fetch = (async () => new Response(body, { status: 200 })) as typeof fetch;
    TestBed.configureTestingModule({ providers: [provideHttpClient(), provideRouter([])] });
    const api = TestBed.inject(ApiService);
    const events: ChatEvent[] = [];
    for await (const ev of api.chat('hi', null, null)) events.push(ev);
    expect(events.map((e) => e.type)).toEqual(['meta', 'delta', 'done']);
    expect((events[1] as { text: string }).text).toBe('Hello [1]');
  });
});
