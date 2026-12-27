import React from 'react';
import * as Slider from '@radix-ui/react-slider';
import * as Switch from '@radix-ui/react-switch';
import * as Tooltip from '@radix-ui/react-tooltip';
import { HelpCircle } from 'lucide-react';
import { cn } from './cn';

export function InfoTip({ content }: { content: string }) {
  return (
    <Tooltip.Provider delayDuration={180}>
      <Tooltip.Root>
        <Tooltip.Trigger asChild>
          <button
            type="button"
            aria-label={content}
            className="inline-flex text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors cursor-help"
          >
            <HelpCircle className="h-3.5 w-3.5" />
          </button>
        </Tooltip.Trigger>
        <Tooltip.Portal>
          <Tooltip.Content
            sideOffset={5}
            className="z-50 max-w-xs rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-xs leading-relaxed text-[var(--text-primary)] shadow-lg"
          >
            {content}
            <Tooltip.Arrow className="fill-[var(--bg-surface)]" />
          </Tooltip.Content>
        </Tooltip.Portal>
      </Tooltip.Root>
    </Tooltip.Provider>
  );
}

export function SliderField({
  label,
  value,
  min,
  max,
  step = 1,
  formatValue,
  onChange,
  tooltip,
  disabled,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  formatValue?: (v: number) => string;
  onChange: (value: number) => void;
  tooltip?: string;
  disabled?: boolean;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)]">
          <span>{label}</span>
          {tooltip && <InfoTip content={tooltip} />}
        </span>
        <span className="font-mono text-xs tabular-nums text-[var(--text-primary)]">
          {formatValue ? formatValue(value) : value}
        </span>
      </div>
      <Slider.Root
        value={[value]}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        onValueChange={(vals) => onChange(vals[0])}
        className={cn(
          'group relative flex h-4 w-full touch-none select-none items-center',
          disabled && 'opacity-45 pointer-events-none'
        )}
      >
        <Slider.Track className="relative h-1 group-hover:h-1.5 w-full grow overflow-hidden rounded-full bg-[var(--border-strong)] transition-all duration-200 ease-[cubic-bezier(0.22,1,0.36,1)]">
          <Slider.Range className="absolute h-full bg-[var(--accent)] transition-colors duration-200 group-hover:bg-[var(--accent-hover)]" />
        </Slider.Track>
        <Slider.Thumb
          aria-label={label}
          className="block h-3.5 w-3.5 rounded-full bg-white border border-[var(--border-strong)] shadow-xs transition-all duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] group-hover:scale-110 group-hover:border-[var(--accent)] hover:scale-125 focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-[var(--accent-glow)] cursor-grab active:cursor-grabbing active:scale-115"
        />
      </Slider.Root>
    </div>
  );
}

export function SwitchField({
  label,
  checked,
  onChange,
  description,
  tooltip,
}: {
  label: string;
  checked: boolean;
  onChange: (val: boolean) => void;
  description?: string;
  tooltip?: string;
}) {
  return (
    <div className="group flex items-center justify-between gap-3 rounded-md transition-colors duration-150">
      <div className="min-w-0">
        <div className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)] transition-colors group-hover:text-[var(--text-primary)]">
          <span>{label}</span>
          {tooltip && <InfoTip content={tooltip} />}
        </div>
        {description && (
          <div className="text-[11px] text-[var(--text-muted)] truncate">{description}</div>
        )}
      </div>
      <Switch.Root
        checked={checked}
        onCheckedChange={onChange}
        aria-label={label}
        className="relative h-5 w-9 shrink-0 rounded-full bg-[var(--border-strong)] transition-all duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] hover:brightness-105 data-[state=checked]:bg-[var(--accent)] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]/40"
      >
        <Switch.Thumb className="block h-4 w-4 translate-x-0.5 rounded-full bg-white shadow-xs transition-transform duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] data-[state=checked]:translate-x-[18px]" />
      </Switch.Root>
    </div>
  );
}

export function SelectField<T extends string>({
  label,
  value,
  options,
  onChange,
  tooltip,
}: {
  label: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (val: T) => void;
  tooltip?: string;
}) {
  return (
    <label className="block space-y-1">
      <span className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)]">
        <span>{label}</span>
        {tooltip && <InfoTip content={tooltip} />}
      </span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value as T)}
        className="w-full h-8 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 text-xs text-[var(--text-primary)] outline-none transition-colors hover:border-[var(--border-strong)] focus:border-[var(--accent)] focus:ring-2 focus:ring-[var(--accent)]/20 cursor-pointer"
      >
        {options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
    </label>
  );
}
