import { inject } from '@angular/core';
import { CanActivateFn, Router } from '@angular/router';
import { AuthService } from './auth.service';

export const authGuard: CanActivateFn = async () => {
  const auth = inject(AuthService);
  if (!auth.isLoggedIn()) return inject(Router).parseUrl('/login');
  if (!auth.user()) await auth.loadUser();
  return auth.isLoggedIn() || inject(Router).parseUrl('/login');
};

export const roleGuard =
  (role: 'editor' | 'admin'): CanActivateFn =>
  async () => {
    const auth = inject(AuthService);
    const user = auth.user() ?? (await auth.loadUser());
    const ok = role === 'admin' ? user?.role === 'admin' : user?.role === 'admin' || user?.role === 'editor';
    return ok || inject(Router).parseUrl('/chat');
  };
