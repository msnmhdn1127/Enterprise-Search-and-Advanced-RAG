import { Component, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { Router } from '@angular/router';
import { AuthService } from '../../core/auth.service';

@Component({
  selector: 'app-login',
  imports: [FormsModule],
  template: `
    <div class="login">
      <form class="card" (ngSubmit)="submit()">
        <h1>Knowledge Search</h1>
        <p class="muted">Ask questions across documents, tickets, wiki pages, chat and email.</p>
        <label>Email <input name="email" type="email" [(ngModel)]="email" required autocomplete="username" /></label>
        <label>
          Password
          <input name="password" type="password" [(ngModel)]="password" required minlength="8"
                 [attr.autocomplete]="mode() === 'login' ? 'current-password' : 'new-password'" />
        </label>
        @if (error()) {
          <p class="error">{{ error() }}</p>
        }
        <button class="primary" type="submit" [disabled]="busy()">
          {{ mode() === 'login' ? 'Sign in' : 'Create account' }}
        </button>
        <button type="button" class="link" (click)="toggle()">
          {{ mode() === 'login' ? 'No account? Register' : 'Have an account? Sign in' }}
        </button>
      </form>
    </div>
  `,
  styles: `
    .login { display: grid; place-items: center; min-height: 100vh; }
    .card { width: 360px; display: flex; flex-direction: column; gap: 12px; }
    h1 { margin: 0; font-size: 22px; }
  `,
})
export class LoginPage {
  private auth = inject(AuthService);
  private router = inject(Router);
  email = '';
  password = '';
  readonly mode = signal<'login' | 'register'>('login');
  readonly error = signal<string | null>(null);
  readonly busy = signal(false);

  toggle() {
    this.mode.update((m) => (m === 'login' ? 'register' : 'login'));
    this.error.set(null);
  }

  async submit() {
    this.busy.set(true);
    this.error.set(null);
    try {
      if (this.mode() === 'login') await this.auth.login(this.email, this.password);
      else await this.auth.register(this.email, this.password);
      this.router.navigate(['/chat']);
    } catch (e: unknown) {
      const detail = (e as { error?: { detail?: unknown } }).error?.detail;
      this.error.set(typeof detail === 'string' ? detail : 'Sign-in failed. Check your email and password.');
    } finally {
      this.busy.set(false);
    }
  }
}
