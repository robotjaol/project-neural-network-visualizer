import React, { useState } from 'react';
import * as Collapsible from '@radix-ui/react-collapsible';
import { ChevronRight } from 'lucide-react';
import { cn } from './cn';

interface CollapsibleSectionProps {
  title: string;
  description?: string;
  icon?: React.ReactNode;
  defaultOpen?: boolean;
  meta?: string;
  children: React.ReactNode;
  className?: string;
}

export function CollapsibleSection({
  title,
  description,
  icon,
  defaultOpen = true,
  meta,
  children,
  className,
}: CollapsibleSectionProps) {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <Collapsible.Root
      open={open}
      onOpenChange={setOpen}
      className={cn('border-b border-[var(--border-hairline)] last:border-b-0', className)}
    >
      <Collapsible.Trigger className="group flex w-full items-center justify-between gap-2 py-3 px-1 text-left transition-colors hover:bg-[var(--bg-hover)] rounded-md cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]/40">
        <div className="flex items-center gap-2 min-w-0">
          <ChevronRight
            className={cn(
              'h-3.5 w-3.5 shrink-0 text-[var(--text-muted)] transition-transform duration-150',
              open && 'rotate-90 text-[var(--text-primary)]'
            )}
          />
          {icon && <span className="text-[var(--text-muted)] shrink-0">{icon}</span>}
          <div className="min-w-0">
            <div className="text-[13px] font-medium text-[var(--text-primary)] truncate">
              {title}
            </div>
            {description && !open && (
              <div className="text-[11px] text-[var(--text-muted)] truncate">{description}</div>
            )}
          </div>
        </div>
        {meta && (
          <span className="text-[11px] font-mono tabular-nums text-[var(--text-muted)] shrink-0">
            {meta}
          </span>
        )}
      </Collapsible.Trigger>
      <Collapsible.Content className="overflow-hidden pb-3.5 pt-1 px-1 space-y-3 animate-fade-up">
        {children}
      </Collapsible.Content>
    </Collapsible.Root>
  );
}
