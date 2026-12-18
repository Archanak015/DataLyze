import React, { Component } from "react";
import { AlertTriangle, RefreshCw, BarChart3, Sliders } from "lucide-react";

/**
 * ChartErrorBoundary
 * Catches any render errors, Recharts issues, NaN/Infinity math exceptions,
 * and memory/syntax failures isolated to a specific chart component.
 * Prevents crashing the entire React tree, page reload, or resetting dashboard state.
 */
export default class ChartErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = {
      hasError: false,
      error: null,
      errorInfo: null,
      retryCount: 0,
    };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    this.setState({ errorInfo });

    // Comprehensive debugging log
    const chartContext = {
      chartType: this.props.chartType || "unknown",
      selectedColumns: {
        x: this.props.xColumn,
        y: this.props.yColumn,
        category: this.props.categoryColumn,
        value: this.props.valueColumn,
      },
      datasetSize: Array.isArray(this.props.data) ? this.props.data.length : 0,
      timestamp: new Date().toISOString(),
      errorName: error?.name,
      errorMessage: error?.message,
      componentStack: errorInfo?.componentStack,
      memory: window.performance?.memory
        ? {
            usedJSHeapSize: `${(window.performance.memory.usedJSHeapSize / 1048576).toFixed(2)} MB`,
            totalJSHeapSize: `${(window.performance.memory.totalJSHeapSize / 1048576).toFixed(2)} MB`,
          }
        : "N/A",
    };

    console.error(`[DataLyze ChartErrorBoundary] Caught crash in <${this.props.chartType || "Chart"}>:`, chartContext);

    if (typeof this.props.onError === "function") {
      this.props.onError(error, chartContext);
    }
  }

  handleRetry = () => {
    this.setState((prev) => ({
      hasError: false,
      error: null,
      errorInfo: null,
      retryCount: prev.retryCount + 1,
    }));
  };

  render() {
    if (this.state.hasError) {
      const height = this.props.height || 420;
      const chartName = (this.props.chartType || "Visualization")
        .charAt(0)
        .toUpperCase() + (this.props.chartType || "Visualization").slice(1);

      return (
        <div
          className="chart-error-fallback"
          style={{
            height: `${height}px`,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            background: "#fffbeb",
            border: "1.5px dashed #f59e0b",
            borderRadius: "12px",
            padding: "24px 32px",
            textAlign: "center",
            color: "#92400e",
            boxShadow: "0 2px 8px rgba(245, 158, 11, 0.08)",
          }}
        >
          <div
            style={{
              width: "48px",
              height: "48px",
              borderRadius: "50%",
              background: "#fef3c7",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              marginBottom: "14px",
            }}
          >
            <AlertTriangle size={26} color="#d97706" />
          </div>

          <h4
            style={{
              fontSize: "15px",
              fontWeight: "700",
              color: "#b45309",
              margin: "0 0 6px",
            }}
          >
            This visualization could not be rendered.
          </h4>

          <p
            style={{
              fontSize: "13px",
              color: "#78350f",
              maxWidth: "460px",
              lineHeight: "1.5",
              margin: "0 0 16px",
            }}
          >
            Please choose different columns or chart settings.
          </p>

          <div
            style={{
              display: "flex",
              gap: "10px",
              flexWrap: "wrap",
              alignItems: "center",
              justifyContent: "center",
            }}
          >
            <button
              type="button"
              onClick={this.handleRetry}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "6px",
                background: "#4f46e5",
                color: "#ffffff",
                border: "none",
                borderRadius: "8px",
                padding: "8px 16px",
                fontSize: "12.5px",
                fontWeight: "600",
                cursor: "pointer",
                boxShadow: "0 2px 4px rgba(79, 70, 229, 0.25)",
              }}
            >
              <RefreshCw size={14} />
              Retry Render
            </button>

            {typeof this.props.onSwitchChart === "function" && (
              <button
                type="button"
                onClick={() => this.props.onSwitchChart("bar")}
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "6px",
                  background: "#ffffff",
                  color: "#334155",
                  border: "1px solid #cbd5e1",
                  borderRadius: "8px",
                  padding: "8px 16px",
                  fontSize: "12.5px",
                  fontWeight: "600",
                  cursor: "pointer",
                }}
              >
                <BarChart3 size={14} color="#64748b" />
                Switch to Bar Chart
              </button>
            )}

            {typeof this.props.onResetColumns === "function" && (
              <button
                type="button"
                onClick={this.props.onResetColumns}
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "6px",
                  background: "#ffffff",
                  color: "#334155",
                  border: "1px solid #cbd5e1",
                  borderRadius: "8px",
                  padding: "8px 16px",
                  fontSize: "12.5px",
                  fontWeight: "600",
                  cursor: "pointer",
                }}
              >
                <Sliders size={14} color="#64748b" />
                Reset Columns
              </button>
            )}
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
