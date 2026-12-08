import { HttpClient } from '@angular/common/http';
import { Injectable, computed, inject, signal } from '@angular/core';
import { Router } from '@angular/router';
import { firstValueFrom } from 'rxjs';
import { User } from './models';

const TOKEN_KEY = 'rag.token';

@Injectable({ providedIn: 'root' })
export class AuthService {
  private http = inject(HttpClient);
  private router = inject(Router);

  readonly token = signal<string | null>(localStorage.getItem(TOKEN_KEY));
  readonly user = signal<User | null>(null);
  readonly isLoggedIn = computed(() => !!this.token());
  readonly canIngest = computed(() => ['editor', 'admin'].includes(this.user()?.role ?? ''));
  readonly isAdmin = computed(() => this.user()?.role === 'admin');

  async login(email: string, password: string): Promise<void> {
    const res = await firstValueFrom(
      this.http.post<{ access_token: string }>('/api/auth/token', { email, password }),
    );
    localStorage.setItem(TOKEN_KEY, res.access_token);
    this.token.set(res.access_token);
    await this.loadUser();
  }

  async register(email: string, password: string): Promise<void> {
    await firstValueFrom(this.http.post('/api/auth/register', { email, password }));
    await this.login(email, password);
  }

  async loadUser(): Promise<User | null> {
    if (!this.token()) return null;
    try {
      const u = await firstValueFrom(this.http.get<User>('/api/auth/me'));
      this.user.set(u);
      return u;
    } catch {
      this.logout();
      return null;
    }
  }

  logout(): void {
    localStorage.removeItem(TOKEN_KEY);
    this.token.set(null);
    this.user.set(null);
    this.router.navigate(['/login']);
  }
}
