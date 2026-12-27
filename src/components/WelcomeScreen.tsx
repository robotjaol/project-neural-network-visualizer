import React, { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';

interface WelcomeScreenProps {
  ready: boolean;
  onComplete: () => void;
}

const MIN_DISPLAY_MS = 1450;

export function WelcomeScreen({ ready, onComplete }: WelcomeScreenProps) {
  const [visible, setVisible] = useState(true);
  const [minElapsed, setMinElapsed] = useState(false);
  const [progress, setProgress] = useState(14);

  useEffect(() => {
    const t = window.setTimeout(() => setMinElapsed(true), MIN_DISPLAY_MS);
    return () => window.clearTimeout(t);
  }, []);

  useEffect(() => {
    if (!visible) return;
    const interval = window.setInterval(() => {
      setProgress((prev) => {
        if (ready && minElapsed) return 100;
        const target = ready ? 92 : 76;
        if (prev >= target) return prev;
        return Math.min(target, prev + Math.max(2, (target - prev) * 0.22));
      });
    }, 90);
    return () => window.clearInterval(interval);
  }, [ready, minElapsed, visible]);

  useEffect(() => {
    if (ready && minElapsed && visible) {
      setProgress(100);
      const exitTimer = window.setTimeout(() => {
        setVisible(false);
      }, 260);
      return () => window.clearTimeout(exitTimer);
    }
  }, [ready, minElapsed, visible]);

  const handleSkip = () => {
    setProgress(100);
    setVisible(false);
  };

  return (
    <AnimatePresence onExitComplete={onComplete}>
      {visible && (
        <motion.div
          key="welcome-neural-people"
          initial={{ opacity: 1 }}
          exit={{ opacity: 0, scale: 1.02 }}
          transition={{ duration: 0.42, ease: [0.22, 1, 0.36, 1] }}
          onClick={handleSkip}
          role="status"
          aria-live="polite"
          aria-label="Welcome Neural People — loading TensorField"
          className="fixed inset-0 z-[100] flex flex-col items-center justify-center overflow-hidden bg-[var(--bg-canvas)] px-6 text-center cursor-pointer select-none"
        >
          {/* Subtle ambient radial gradient + neural lattice lines */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 opacity-60 dark:opacity-50"
            style={{
              background:
                'radial-gradient(circle at 50% 44%, var(--accent-soft) 0%, transparent 56%)',
            }}
          />

          <svg
            aria-hidden="true"
            viewBox="0 0 640 360"
            className="pointer-events-none absolute inset-0 h-full w-full max-w-4xl m-auto opacity-[0.22] dark:opacity-[0.28]"
          >
            {[
              [120, 110, 320, 180],
              [120, 250, 320, 180],
              [520, 100, 320, 180],
              [520, 260, 320, 180],
              [220, 70, 320, 180],
              [420, 290, 320, 180],
            ].map(([x1, y1, x2, y2], idx) => (
              <motion.line
                key={idx}
                x1={x1}
                y1={y1}
                x2={x2}
                y2={y2}
                stroke={idx % 2 === 0 ? 'var(--accent)' : 'var(--class-a)'}
                strokeWidth="1.2"
                strokeLinecap="round"
                initial={{ pathLength: 0, opacity: 0 }}
                animate={{ pathLength: 1, opacity: [0.25, 0.7, 0.35] }}
                transition={{
                  duration: 1.4,
                  delay: idx * 0.08,
                  ease: [0.22, 1, 0.36, 1],
                }}
              />
            ))}
            {[
              [120, 110],
              [120, 250],
              [520, 100],
              [520, 260],
              [220, 70],
              [420, 290],
            ].map(([cx, cy], idx) => (
              <motion.circle
                key={`n-${idx}`}
                cx={cx}
                cy={cy}
                r="4"
                fill={idx % 2 === 0 ? 'var(--accent)' : 'var(--class-a)'}
                initial={{ scale: 0, opacity: 0 }}
                animate={{ scale: [0.8, 1.2, 1], opacity: 0.75 }}
                transition={{ duration: 0.8, delay: 0.1 + idx * 0.06 }}
              />
            ))}
          </svg>

          {/* Center Welcome Composition */}
          <div className="relative z-10 flex flex-col items-center max-w-md w-full space-y-6">
            {/* App Icon with subtle breathing ring */}
            <motion.div
              initial={{ opacity: 0, scale: 0.88, y: 8 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              transition={{ duration: 0.52, ease: [0.22, 1, 0.36, 1] }}
              className="relative"
            >
              <motion.div
                aria-hidden="true"
                animate={{ scale: [1, 1.16, 1], opacity: [0.35, 0.08, 0.35] }}
                transition={{ duration: 2.2, repeat: Infinity, ease: 'easeInOut' }}
                className="absolute -inset-2 rounded-3xl bg-[var(--accent)]"
              />
              <img
                src="/src/assets/images/tensorfield_app_icon_1798350689662.jpg"
                alt="TensorField"
                className="relative h-16 w-16 rounded-2xl object-cover shadow-lg border border-[var(--border-strong)]"
                referrerPolicy="no-referrer"
              />
            </motion.div>

            {/* Primary Greeting */}
            <motion.div
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.55, delay: 0.1, ease: [0.22, 1, 0.36, 1] }}
              className="space-y-2"
            >
              <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight leading-[1.12] text-[var(--text-primary)]">
                Welcome Neural
                <br />
                People
              </h1>
              <p className="text-xs sm:text-[13px] text-[var(--text-muted)]">
                Preparing your TensorField neural network laboratory…
              </p>
            </motion.div>

            {/* Smooth Progress Bar */}
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.45, delay: 0.22, ease: [0.22, 1, 0.36, 1] }}
              className="w-full max-w-[240px] space-y-2"
            >
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--border-strong)]/60">
                <motion.div
                  initial={{ width: '10%' }}
                  animate={{ width: `${Math.round(progress)}%` }}
                  transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
                  className="h-full rounded-full bg-[var(--accent)]"
                />
              </div>
              <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-[var(--text-muted)]">
                <span>{ready && minElapsed ? 'Ready' : 'Initializing engine'}</span>
                <span>{Math.round(progress)}%</span>
              </div>
            </motion.div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
