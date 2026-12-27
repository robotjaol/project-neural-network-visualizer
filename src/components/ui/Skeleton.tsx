import React from 'react';
import { motion } from 'framer-motion';
import { cn } from './cn';
import type { WorkspaceId } from '../../domain/types';

export function Skeleton({ className }: { className?: string }) {
  return (
    <div
      aria-hidden="true"
      className={cn('skeleton-shimmer rounded-lg', className)}
    />
  );
}

export function LoadingSpinner({
  size = 'sm',
  className,
}: {
  size?: 'xs' | 'sm' | 'md';
  className?: string;
}) {
  const dim = size === 'xs' ? 'h-3 w-3' : size === 'sm' ? 'h-3.5 w-3.5' : 'h-5 w-5';
  return (
    <svg
      className={cn('animate-spin text-current', dim, className)}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
    >
      <circle
        className="opacity-25"
        cx="12"
        cy="12"
        r="10"
        stroke="currentColor"
        strokeWidth="3"
      />
      <path
        className="opacity-90"
        fill="currentColor"
        d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
      />
    </svg>
  );
}

export function TopLoadingBar({ active, label }: { active: boolean; label?: string }) {
  return (
    <div
      className={cn(
        'loading-bar-track h-[2px] w-full shrink-0 transition-opacity duration-200',
        active ? 'opacity-100 bg-[var(--accent-soft)]' : 'opacity-0 pointer-events-none'
      )}
      role={active ? 'progressbar' : undefined}
      aria-label={active ? label ?? 'Loading' : undefined}
    >
      {active && <div className="loading-bar-indicator" />}
    </div>
  );
}

export function WorkspaceSkeleton({ workspace }: { workspace: WorkspaceId }) {
  return (
    <motion.div
      initial={{ opacity: 0.45 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
      className="flex-1 w-full min-h-0 overflow-hidden p-4 lg:p-6 max-w-[1380px] mx-auto space-y-5"
      aria-busy="true"
      aria-label={`Loading ${workspace} workspace`}
    >
      {workspace === 'playground' ? (
        <div className="grid grid-cols-1 lg:grid-cols-[248px_1fr] gap-5 h-full">
          <div className="hidden lg:flex flex-col gap-3 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4">
            <Skeleton className="h-7 w-full" />
            <Skeleton className="h-4 w-28 mt-2" />
            <Skeleton className="h-16 w-full" />
            <Skeleton className="h-16 w-full" />
            <Skeleton className="h-8 w-full mt-2" />
            <Skeleton className="h-24 w-full" />
          </div>
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-4">
              <div className="space-y-2">
                <Skeleton className="h-6 w-56" />
                <Skeleton className="h-3.5 w-72" />
              </div>
              <div className="flex gap-4">
                <Skeleton className="h-10 w-16" />
                <Skeleton className="h-10 w-16" />
                <Skeleton className="h-10 w-20" />
              </div>
            </div>
            <div className="grid grid-cols-1 xl:grid-cols-[minmax(290px,350px)_1fr] gap-4">
              <Skeleton className="h-[340px] w-full rounded-xl" />
              <div className="space-y-3">
                <Skeleton className="h-[195px] w-full rounded-xl" />
                <div className="grid grid-cols-2 gap-3">
                  <Skeleton className="h-[132px] w-full rounded-xl" />
                  <Skeleton className="h-[132px] w-full rounded-xl" />
                </div>
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--border-hairline)] pb-4">
            <div className="space-y-2">
              <Skeleton className="h-6 w-64" />
              <Skeleton className="h-3.5 w-80" />
            </div>
            <Skeleton className="h-8 w-56 rounded-lg" />
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <Skeleton className="h-44 w-full rounded-xl" />
            <Skeleton className="h-44 w-full rounded-xl" />
          </div>
          <Skeleton className="h-64 w-full rounded-xl" />
        </div>
      )}
    </motion.div>
  );
}
