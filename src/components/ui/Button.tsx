import React from 'react';
import { cn } from './cn';

export type ButtonVariant = 'primary' | 'secondary' | 'tertiary' | 'destructive' | 'icon';
export type ButtonSize = 'sm' | 'md' | 'icon';

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = 'secondary', size = 'md', type = 'button', ...props }, ref) => {
    const base =
      'inline-flex items-center justify-center gap-1.5 rounded-lg font-medium whitespace-nowrap shrink-0 transition-all duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]/50 focus-visible:ring-offset-1 focus-visible:ring-offset-[var(--bg-canvas)] disabled:opacity-45 disabled:pointer-events-none active:scale-[0.97] cursor-pointer';

    const variants: Record<ButtonVariant, string> = {
      primary:
        'bg-[var(--accent)] text-white hover:bg-[var(--accent-hover)] hover:-translate-y-[1px] hover:shadow-sm shadow-xs',
      secondary:
        'bg-[var(--bg-surface)] text-[var(--text-primary)] border border-[var(--border-hairline)] hover:bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] hover:-translate-y-[0.5px]',
      tertiary:
        'bg-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]',
      destructive:
        'bg-red-600 text-white hover:bg-red-700 hover:-translate-y-[0.5px] dark:bg-red-600 dark:hover:bg-red-500',
      icon:
        'bg-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] hover:scale-[1.06] border border-transparent hover:border-[var(--border-hairline)]',
    };

    const sizes: Record<ButtonSize, string> = {
      sm: 'h-7 px-2.5 text-xs',
      md: 'h-8.5 px-3.5 text-[13px]',
      icon: 'h-8 w-8 p-0 text-sm',
    };

    return (
      <button
        ref={ref}
        type={type}
        className={cn(base, variants[variant], sizes[size], className)}
        {...props}
      />
    );
  }
);

Button.displayName = 'Button';
