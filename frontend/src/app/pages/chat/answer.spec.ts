import { TestBed } from '@angular/core/testing';
import { AnswerComponent } from './answer';

describe('AnswerComponent', () => {
  it('turns [n] markers into citation buttons and keeps text as text', async () => {
    await TestBed.configureTestingModule({ imports: [AnswerComponent] }).compileComponents();
    const fixture = TestBed.createComponent(AnswerComponent);
    fixture.componentRef.setInput('text', 'Expenses are due in 30 days [1][2]. <b>not html</b>');
    fixture.componentRef.setInput('sources', [1]);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;
    const cites = el.querySelectorAll('button.cite');
    expect(cites.length).toBe(2);
    expect(cites[1].classList.contains('unknown')).toBe(true);
    expect(el.querySelector('b')).toBeNull();
    expect(el.textContent).toContain('<b>not html</b>');
  });
});
