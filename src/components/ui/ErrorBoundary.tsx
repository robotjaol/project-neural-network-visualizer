import React from 'react';
import { Button } from './Button';

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  state: State = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || 'An unexpected rendering error occurred.' };
  }

  componentDidCatch(error: Error) {
    console.error('TensorField boundary caught error:', error);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="flex min-h-[320px] flex-col items-center justify-center p-8 text-center">
          <h2 className="text-lg font-semibold text-[var(--text-primary)]">
            Workspace Recovery Required
          </h2>
          <p className="mt-2 max-w-md text-sm text-[var(--text-secondary)]">
            {this.state.message}
          </p>
          <Button
            variant="primary"
            className="mt-4"
            onClick={() => this.setState({ hasError: false, message: '' })}
          >
            Reload Workspace
          </Button>
        </div>
      );
    }
    return this.props.children;
  }
}
