import React, { useState, useEffect, useRef } from "react";
import {
  BarChart3,
  Sparkles,
  ArrowRight,
  Database,
  GitBranch,
  FileSpreadsheet,
  Zap,
  Shield,
  Layers,
  CheckCircle2,
  TrendingUp,
  Cpu,
  Bot,
  Play,
  ExternalLink,
  ChevronRight,
  Table,
  Lock,
  Globe,
  Users,
  Check,
  X,
  AlertTriangle,
  Sliders,
  Activity,
  Radio
} from "lucide-react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid
} from "recharts";

// ============================================================================
// HIGH-PERFORMANCE ANIMATED COUNTER (Zero external dependencies)
// Uses requestAnimationFrame + easeOutExpo, triggered once via IntersectionObserver
// ============================================================================
function AnimatedCounter({ value, prefix = "", suffix = "", decimals = 0, duration = 1600 }) {
  const [displayVal, setDisplayVal] = useState(0);
  const elementRef = useRef(null);
  const hasAnimated = useRef(false);

  useEffect(() => {
    const el = elementRef.current;
    if (!el) return;

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting && !hasAnimated.current) {
            hasAnimated.current = true;
            observer.unobserve(entry.target);

            const startVal = 0;
            const endVal = Number(value);
            const startTime = performance.now();

            const step = (currentTime) => {
              const elapsed = currentTime - startTime;
              const progress = Math.min(elapsed / duration, 1);
              // easeOutExpo for ultra-smooth decel
              const ease = progress === 1 ? 1 : 1 - Math.pow(2, -10 * progress);
              const current = startVal + (endVal - startVal) * ease;
              setDisplayVal(current);

              if (progress < 1) {
                requestAnimationFrame(step);
              } else {
                setDisplayVal(endVal);
              }
            };

            requestAnimationFrame(step);
          }
        });
      },
      { threshold: 0.15 }
    );

    observer.observe(el);
    return () => observer.disconnect();
  }, [value, duration]);

  const formatted = decimals > 0
    ? displayVal.toFixed(decimals)
    : Math.round(displayVal).toLocaleString();

  return (
    <span ref={elementRef}>
      {prefix}{formatted}{suffix}
    </span>
  );
}

// ============================================================================
// INTERACTIVE HERO DASHBOARD DATASETS (Time Ranges, Metrics & Outliers)
// ============================================================================
const HERO_TIMELINES = {
  "7D": {
    label: "Last 7 Days",
    data: [
      { label: "Mon", revenue: 41000, users: 18500, conversion: 4.1, anomaly: false },
      { label: "Tue", revenue: 49000, users: 21400, conversion: 4.3, anomaly: false },
      { label: "Wed", revenue: 53000, users: 22800, conversion: 4.5, anomaly: false },
      { label: "Thu", revenue: 84000, users: 36200, conversion: 5.6, anomaly: true, anomalyNote: "3.4σ spike: Flash promotional campaign" },
      { label: "Fri", revenue: 64000, users: 28900, conversion: 4.8, anomaly: false },
      { label: "Sat", revenue: 51000, users: 23100, conversion: 4.2, anomaly: false },
      { label: "Sun", revenue: 59000, users: 25400, conversion: 4.6, anomaly: false }
    ],
    kpis: {
      revenue: { num: 401000, display: "$401,000", change: "+24.2%", note: "vs previous 7 days" },
      users: { num: 176300, display: "176,300", change: "+16.8%", note: "active profiles" },
      conversion: { num: 4.58, display: "4.58%", change: "+0.7%", note: "checkout conversion" },
      anomalies: { num: 1, display: "1 Outlier", change: "Detected Thu", note: "3.4σ anomaly flag" }
    }
  },
  "30D": {
    label: "Last 30 Days",
    data: [
      { label: "Wk 1", revenue: 145000, users: 58000, conversion: 4.2, anomaly: false },
      { label: "Wk 2", revenue: 189000, users: 72000, conversion: 4.5, anomaly: false },
      { label: "Wk 3", revenue: 310000, users: 118000, conversion: 5.9, anomaly: true, anomalyNote: "4.1σ spike: Viral developer product launch" },
      { label: "Wk 4", revenue: 225000, users: 84000, conversion: 4.7, anomaly: false }
    ],
    kpis: {
      revenue: { num: 869000, display: "$869,000", change: "+31.2%", note: "monthly GMV" },
      users: { num: 332000, display: "332,000", change: "+22.5%", note: "monthly records" },
      conversion: { num: 4.82, display: "4.82%", change: "+0.9%", note: "avg conversion" },
      anomalies: { num: 1, display: "1 Outlier", change: "Detected Wk 3", note: "4.1σ volume peak" }
    }
  },
  "90D": {
    label: "Last 90 Days",
    data: [
      { label: "Q1-W1", revenue: 42000, users: 16500, conversion: 3.9, anomaly: false },
      { label: "Q1-W2", revenue: 54000, users: 19800, conversion: 4.1, anomaly: false },
      { label: "Q1-W3", revenue: 49000, users: 18200, conversion: 4.0, anomaly: false },
      { label: "Q1-W4", revenue: 122000, users: 44000, conversion: 5.6, anomaly: true, anomalyNote: "Outlier 1: Multi-region tier expansion" },
      { label: "Q2-W1", revenue: 82000, users: 31000, conversion: 4.5, anomaly: false },
      { label: "Q2-W2", revenue: 91000, users: 34500, conversion: 4.6, anomaly: false },
      { label: "Q2-W3", revenue: 178000, users: 61000, conversion: 6.2, anomaly: true, anomalyNote: "Outlier 2: Enterprise annual renewals" },
      { label: "Q2-W4", revenue: 148000, users: 51000, conversion: 5.2, anomaly: false }
    ],
    kpis: {
      revenue: { num: 2842500, display: "$2,842,500", change: "+32.4%", note: "quarterly cohort" },
      users: { num: 142500, display: "142,500", change: "+18.2%", note: "profiled records" },
      conversion: { num: 4.88, display: "4.88%", change: "+0.9%", note: "composite rate" },
      anomalies: { num: 3, display: "3 Flagged", change: "IQR 99.4%", note: "statistical confidence" }
    }
  },
  "YTD": {
    label: "Year to Date",
    data: [
      { label: "Jan", revenue: 180000, users: 65000, conversion: 3.8, anomaly: false },
      { label: "Feb", revenue: 210000, users: 74000, conversion: 4.0, anomaly: false },
      { label: "Mar", revenue: 260000, users: 91000, conversion: 4.3, anomaly: false },
      { label: "Apr", revenue: 245000, users: 87000, conversion: 4.2, anomaly: false },
      { label: "May", revenue: 360000, users: 124000, conversion: 5.1, anomaly: true, anomalyNote: "Outlier: Tier-1 enterprise ingestion" },
      { label: "Jun", revenue: 390000, users: 135000, conversion: 5.2, anomaly: false },
      { label: "Jul", revenue: 430000, users: 152000, conversion: 5.4, anomaly: false },
      { label: "Aug", revenue: 540000, users: 189000, conversion: 5.9, anomaly: true, anomalyNote: "Outlier: Global partner integration" }
    ],
    kpis: {
      revenue: { num: 4980000, display: "$4,980,000", change: "+44.1%", note: "YTD cumulative" },
      users: { num: 917000, display: "917,000", change: "+38.6%", note: "YTD total records" },
      conversion: { num: 4.95, display: "4.95%", change: "+1.2%", note: "annual average" },
      anomalies: { num: 4, display: "4 Flagged", change: "Multi-cohort", note: "seasonal outliers" }
    }
  }
};

// ============================================================================
// SIMULATED COPILOT CONVERSATIONS (Click-to-stream preview)
// ============================================================================
const COPILOT_PREVIEWS = {
  surge: {
    question: "Why did revenue surge in Q2?",
    answer: "DataLyze identified a +32.4% revenue surge in Q2. Regression analysis confirms this was driven primarily by enterprise contract renewals in the EMEA region (r=0.88 correlation). Two transactions in week 3 exceeded the 3σ volume threshold with zero churn anomalies detected."
  },
  retention: {
    question: "Compare EMEA vs APAC retention rate",
    answer: "Enterprise accounts in EMEA recorded a 98.4% annual retention rate, compared to 91.2% in APAC. The retention delta is strongly correlated with automated webhook integration usage (86% adoption in EMEA vs 48% in APAC)."
  },
  anomalies: {
    question: "Are there any anomalies in transaction fees?",
    answer: "Yes, 3 transaction spikes were isolated in the active dataset exceeding the IQR 99.4% confidence boundary. All 3 correlate with cross-border currency conversion fees on high-tier enterprise invoices; baseline figures have been normalized."
  }
};

// ============================================================================
// MULTI-SOURCE FABRIC INTERACTIVE NODES
// ============================================================================
const FABRIC_NODES = {
  postgres: {
    name: "PostgreSQL Production",
    type: "Relational SQL",
    icon: Database,
    color: "#38bdf8",
    latency: "24ms",
    status: "Active In-Memory",
    rows: "142,500 rows",
    tables: ["customers", "invoices", "cohort_events", "audit_log"],
    security: "AES-256 GCM Transport"
  },
  mongodb: {
    name: "MongoDB Atlas Cluster",
    type: "Document NoSQL",
    icon: Database,
    color: "#34d399",
    latency: "38ms",
    status: "Synchronized",
    rows: "89,400 docs",
    tables: ["user_sessions", "event_telemetry", "feature_flags"],
    security: "Private VPC Peering"
  },
  github: {
    name: "GitHub Repository Analytics",
    type: "Git Commit Stream",
    icon: GitBranch,
    color: "#c084fc",
    latency: "62ms",
    status: "Live Webhook",
    rows: "12,490 commits",
    tables: ["commits", "pull_requests", "contributors", "releases"],
    security: "OAuth 2.0 Scoped"
  },
  synthetic: {
    name: "AI Synthetic Model Data",
    type: "Agentic Generator",
    icon: Sparkles,
    color: "#fbbf24",
    latency: "12ms",
    status: "In-Memory Generated",
    rows: "50,000 rows",
    tables: ["churn_predictions", "market_simulations", "monte_carlo"],
    security: "Ephemeral RAM Only"
  }
};

// ============================================================================
// PLAYGROUND DATASETS
// ============================================================================
const PLAYGROUND_DATASETS = {
  ecommerce: {
    id: "ecommerce",
    title: "E-Commerce Revenue Growth",
    badge: "Sales & Orders",
    description: "Multi-channel monthly gross merchandise volume and customer acquisition cohorts.",
    kpis: [
      { label: "Total Revenue", val: 1482900, display: "$1,482,900", change: "+24.8%", positive: true },
      { label: "Active Orders", val: 18420, display: "18,420", change: "+14.2%", positive: true },
      { label: "Average Order Value", val: 80.5, display: "$80.50", change: "+8.9%", positive: true },
      { label: "Anomaly Alert", val: 0, display: "0 Critical", change: "Optimal", positive: true }
    ],
    chartData: [
      { month: "Jan", revenue: 84000, orders: 1120 },
      { month: "Feb", revenue: 98000, orders: 1290 },
      { month: "Mar", revenue: 112000, orders: 1450 },
      { month: "Apr", revenue: 104000, orders: 1380 },
      { month: "May", revenue: 135000, orders: 1720 },
      { month: "Jun", revenue: 168000, orders: 2100 },
      { month: "Jul", revenue: 184000, orders: 2310 },
      { month: "Aug", revenue: 215000, orders: 2680 }
    ],
    metricKey: "revenue",
    metricColor: "#6366f1",
    insight: "AI Rationale: Sustained 24.8% GMV acceleration driven primarily by returning tier-2 enterprise subscribers with zero churn anomalies."
  },
  gdp: {
    id: "gdp",
    title: "Global Economic Indicators",
    badge: "World Bank Data",
    description: "Cross-national GDP expansion index across leading emerging and mature markets.",
    kpis: [
      { label: "Economies Indexed", val: 194, display: "194 Nations", change: "Global", positive: true },
      { label: "Median Growth", val: 3.42, display: "3.42%", change: "+0.8%", positive: true },
      { label: "Outlier Nations", val: 4, display: "4 Flagged", change: "High Volatility", positive: false },
      { label: "Correlation Score", val: 0.89, display: "0.89", change: "Strong Trend", positive: true }
    ],
    chartData: [
      { month: "2018", revenue: 42, orders: 190 },
      { month: "2019", revenue: 58, orders: 210 },
      { month: "2020", revenue: 31, orders: 140 },
      { month: "2021", revenue: 76, orders: 280 },
      { month: "2022", revenue: 88, orders: 310 },
      { month: "2023", revenue: 95, orders: 340 },
      { month: "2024", revenue: 108, orders: 390 }
    ],
    metricKey: "revenue",
    metricColor: "#10b981",
    insight: "AI Rationale: Rebound trajectories post-2021 reveal a 0.89 correlation between tech export volumes and resilience against inflationary dips."
  },
  devcommits: {
    id: "devcommits",
    title: "Dev Velocity & Git Activity",
    badge: "GitHub OSS Analytics",
    description: "Repository commit frequency, author distributions, and pull request velocity.",
    kpis: [
      { label: "Total Commits", val: 12490, display: "12,490", change: "+31.2%", positive: true },
      { label: "Core Authors", val: 84, display: "84 Devs", change: "+12", positive: true },
      { label: "Merge Velocity", val: 4.2, display: "4.2 hrs", change: "-42% time", positive: true },
      { label: "Release Cycles", val: 14, display: "Bi-Weekly", change: "Consistent", positive: true }
    ],
    chartData: [
      { month: "Wk 1", revenue: 140, orders: 45 },
      { month: "Wk 2", revenue: 210, orders: 62 },
      { month: "Wk 3", revenue: 185, orders: 58 },
      { month: "Wk 4", revenue: 290, orders: 94 },
      { month: "Wk 5", revenue: 340, orders: 110 },
      { month: "Wk 6", revenue: 410, orders: 135 }
    ],
    metricKey: "revenue",
    metricColor: "#a855f7",
    insight: "AI Rationale: Commit momentum peaked in Wk 6 following the architecture refactor, with top 5 contributors driving 54% of code merges."
  }
};

// ============================================================================
// REDESIGNED COMPARISON TABLE FEATURES DATA
// ============================================================================
const COMPARISON_FEATURES = [
  {
    id: "speed",
    category: "VELOCITY & PIPELINES",
    icon: Zap,
    iconColor: "#f59e0b",
    iconBg: "rgba(245, 158, 11, 0.14)",
    title: "Time to First Insight",
    desc: "From initial raw data connection to interactive executive charts and insights",
    legacy: {
      title: "Hours to Days",
      desc: "Requires manual schema modeling, ETL pipelines, warehouse staging, and indexing.",
      badge: "Slow & Brittle",
      negative: true
    },
    datalyze: {
      title: "Under 3 Seconds",
      desc: "Instant in-memory compilation with zero ETL pipelines or warehouse setup required.",
      badge: "Instant Real-Time",
      highlight: true
    }
  },
  {
    id: "anomaly",
    category: "DIAGNOSTIC INTELLIGENCE",
    icon: AlertTriangle,
    iconColor: "#ef4444",
    iconBg: "rgba(239, 68, 68, 0.14)",
    title: "Anomaly & Outlier Isolation",
    desc: "Automated mathematical detection of spikes, dips, and statistical residuals",
    legacy: {
      title: "Manual Thresholds & Rules",
      desc: "Analysts must write custom SQL CASE alerts and manually refresh static dashboards.",
      badge: "High Maintenance",
      negative: true
    },
    datalyze: {
      title: "Autonomous IQR & 3.0σ",
      desc: "Self-directed statistical algorithms isolate outliers and explain variance on ingestion.",
      badge: "99.8% Precision",
      highlight: true
    }
  },
  {
    id: "fabric",
    category: "DATA INGESTION & FABRIC",
    icon: Layers,
    iconColor: "#38bdf8",
    iconBg: "rgba(56, 189, 248, 0.14)",
    title: "Multi-Source Agility",
    desc: "Unified analytical canvas across relational, document, code, and files",
    legacy: {
      title: "Rigid Warehouses Only",
      desc: "Data must be centralized in Snowflake/BigQuery before querying can take place.",
      badge: "Siloed Pipelines",
      negative: true
    },
    datalyze: {
      title: "Direct Multi-Source Fabric",
      desc: "PostgreSQL, MySQL, SQLite, MongoDB Atlas, Git, and CSV/Excel unified seamlessly.",
      badge: "Zero Schema Lock-In",
      highlight: true
    }
  },
  {
    id: "copilot",
    category: "AGENTIC REASONING",
    icon: Bot,
    iconColor: "#c084fc",
    iconBg: "rgba(192, 132, 252, 0.14)",
    title: "Conversational AI Copilot",
    desc: "Natural language query interface backed by live row-level mathematical reasoning",
    legacy: {
      title: "Generic Text Wrappers",
      desc: "Superficial chatbots that hallucinate numbers without dataset context or row retrieval.",
      badge: "Unverified RAG",
      negative: true
    },
    datalyze: {
      title: "Schema-Grounded Agent",
      desc: "Row-level data retrieval passes exact records into the LLM for guaranteed accuracy.",
      badge: "Deterministic Output",
      highlight: true
    }
  },
  {
    id: "accessibility",
    category: "TEAM EMPOWERMENT",
    icon: Users,
    iconColor: "#34d399",
    iconBg: "rgba(52, 211, 153, 0.14)",
    title: "Technical Skill Required",
    desc: "Level of engineering expertise needed to explore data and build dashboards",
    legacy: {
      title: "Data Specialists Required",
      desc: "Requires dedicated data engineers, DBA admins, and certified BI power users.",
      badge: "Engineering Dependency",
      negative: true
    },
    datalyze: {
      title: "Zero Code Self-Serve",
      desc: "Intuitive auto-generated charts, conversational queries, and 1-click reports for all teams.",
      badge: "100% Self-Serve",
      highlight: true
    }
  },
  {
    id: "governance",
    category: "ENTERPRISE PRIVACY",
    icon: Shield,
    iconColor: "#06b6d4",
    iconBg: "rgba(6, 182, 212, 0.14)",
    title: "Data Sovereignty & Privacy",
    desc: "Physical storage footprints and data retention policies",
    legacy: {
      title: "Permanent Cloud Copies",
      desc: "Data is duplicated and retained indefinitely in third-party proprietary server caches.",
      badge: "Data Duplication",
      negative: true
    },
    datalyze: {
      title: "100% Ephemeral In-RAM",
      desc: "Processed in active memory only; zero persistent disk writes. SOC 2 & GDPR compliant.",
      badge: "Ephemeral Security",
      highlight: true
    }
  },
  {
    id: "roi",
    category: "TOTAL COST OF OWNERSHIP",
    icon: TrendingUp,
    iconColor: "#fbbf24",
    iconBg: "rgba(251, 191, 36, 0.14)",
    title: "Licensing & Maintenance",
    desc: "Annual platform cost, viewer/creator licenses, and implementation fees",
    legacy: {
      title: "$80k+ / Year + Infrastructure",
      desc: "Steep per-seat creator/viewer pricing, warehouse compute fees, and months of onboarding.",
      badge: "High TCO",
      negative: true
    },
    datalyze: {
      title: "Instant Setup • High ROI",
      desc: "Generous free sandbox tier, flat team pricing, and zero infrastructure overhead.",
      badge: "10x ROI",
      highlight: true
    }
  }
];

// ============================================================================
// MAIN LANDING PAGE COMPONENT
// ============================================================================
export default function LandingPage({
  user,
  onOpenLogin,
  onOpenRegister,
  onLaunchDemo,
  onGoToStudio
}) {
  // Hero interactive state
  const [activeHeroTab, setActiveHeroTab] = useState("kpi");
  const [heroTimeRange, setHeroTimeRange] = useState("90D");
  const [heroMetric, setHeroMetric] = useState("revenue"); // revenue, users, conversion, anomalies
  const [heroChartStyle, setHeroChartStyle] = useState("area"); // area, bar, line
  const [highlightAnomalies, setHighlightAnomalies] = useState(true);

  // Copilot simulation state
  const [copilotQuestionKey, setCopilotQuestionKey] = useState("surge");
  const [copilotTyping, setCopilotTyping] = useState(false);
  const [copilotDisplayedText, setCopilotDisplayedText] = useState(COPILOT_PREVIEWS.surge.answer);

  // Multi-source fabric active node
  const [selectedFabricKey, setSelectedFabricKey] = useState("postgres");

  // Playground state
  const [activePlayground, setActivePlayground] = useState("ecommerce");

  const currentHeroTimeline = HERO_TIMELINES[heroTimeRange] || HERO_TIMELINES["90D"];
  const currentFabric = FABRIC_NODES[selectedFabricKey] || FABRIC_NODES.postgres;
  const currentPlayground = PLAYGROUND_DATASETS[activePlayground] || PLAYGROUND_DATASETS.ecommerce;

  // --------------------------------------------------------------------------
  // PARALLAX BACKGROUND EFFECT (60fps, passive listener + requestAnimationFrame)
  // --------------------------------------------------------------------------
  useEffect(() => {
    let animationFrameId;
    let ticking = false;

    const glow1 = document.querySelector(".ambient-glow-1");
    const glow2 = document.querySelector(".ambient-glow-2");
    const glow3 = document.querySelector(".ambient-glow-3");
    const grid = document.querySelector(".bg-grid-overlay");

    const updateParallax = () => {
      const scrollY = window.scrollY;
      if (glow1) glow1.style.transform = `translate3d(-50%, ${scrollY * 0.16}px, 0)`;
      if (glow2) glow2.style.transform = `translate3d(0, ${scrollY * -0.12}px, 0)`;
      if (glow3) glow3.style.transform = `translate3d(0, ${scrollY * 0.08}px, 0)`;
      if (grid) grid.style.transform = `translate3d(0, ${scrollY * 0.04}px, 0)`;
      ticking = false;
    };

    const onScroll = () => {
      if (!ticking) {
        animationFrameId = requestAnimationFrame(updateParallax);
        ticking = true;
      }
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      if (animationFrameId) cancelAnimationFrame(animationFrameId);
    };
  }, []);

  // --------------------------------------------------------------------------
  // SCROLL REVEAL ANIMATIONS (IntersectionObserver, GPU accelerated)
  // --------------------------------------------------------------------------
  useEffect(() => {
    const elements = document.querySelectorAll(".reveal-on-scroll");
    if (!elements.length) return;

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-revealed");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.1, rootMargin: "0px 0px -40px 0px" }
    );

    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

  // --------------------------------------------------------------------------
  // COPILOT TYPEWRITER SIMULATION
  // --------------------------------------------------------------------------
  const handleSelectCopilotQuestion = (key) => {
    if (copilotTyping || key === copilotQuestionKey) return;
    setCopilotQuestionKey(key);
    setCopilotTyping(true);
    setCopilotDisplayedText("");

    const fullText = COPILOT_PREVIEWS[key].answer;
    let idx = 0;
    const interval = setInterval(() => {
      idx += 3;
      if (idx >= fullText.length) {
        setCopilotDisplayedText(fullText);
        setCopilotTyping(false);
        clearInterval(interval);
      } else {
        setCopilotDisplayedText(fullText.slice(0, idx));
      }
    }, 20);
  };

  // --------------------------------------------------------------------------
  // BENTO CARD SPOTLIGHT ON MOUSE MOVE
  // --------------------------------------------------------------------------
  const handleBentoMouseMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    e.currentTarget.style.setProperty("--mouse-x", `${x}px`);
    e.currentTarget.style.setProperty("--mouse-y", `${y}px`);
  };

  // --------------------------------------------------------------------------
  // SMOOTH ANCHOR SCROLLING WITH OFFSET
  // --------------------------------------------------------------------------
  const scrollToSection = (e, id) => {
    e.preventDefault();
    const el = document.getElementById(id);
    if (el) {
      const top = el.getBoundingClientRect().top + window.pageYOffset - 90;
      window.scrollTo({ top, behavior: "smooth" });
    }
  };

  // Helper for Hero Chart formatting
  const getMetricDataKey = () => {
    if (heroMetric === "users") return "users";
    if (heroMetric === "conversion") return "conversion";
    return "revenue";
  };

  const getMetricColor = () => {
    if (heroMetric === "users") return "#38bdf8";
    if (heroMetric === "conversion") return "#10b981";
    if (heroMetric === "anomalies") return "#f59e0b";
    return "#818cf8";
  };

  return (
    <div className="datalyze-landing">
      {/* SCOPED LANDING STYLES */}
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        .datalyze-landing {
          min-height: 100vh;
          background: #080c15;
          color: #f8fafc;
          font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
          overflow-x: hidden;
          position: relative;
          -webkit-font-smoothing: antialiased;
        }

        .datalyze-landing * {
          box-sizing: border-box;
        }

        /* HARDWARE-ACCELERATED KEYFRAMES */
        @keyframes heroEntrance {
          0% {
            opacity: 0;
            transform: translate3d(0, 24px, 0);
            filter: blur(4px);
          }
          100% {
            opacity: 1;
            transform: translate3d(0, 0, 0);
            filter: blur(0px);
          }
        }

        @keyframes pulseRadar {
          0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.7); }
          70% { box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }
          100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
        }

        @keyframes shimmerSwipe {
          0% { transform: translateX(-150%) skewX(-20deg); }
          100% { transform: translateX(250%) skewX(-20deg); }
        }

        @keyframes glowPulse {
          0%, 100% { opacity: 0.16; transform: scale(1); }
          50% { opacity: 0.26; transform: scale(1.06); }
        }

        @keyframes pingIndicator {
          0% { transform: scale(0.95); opacity: 0.8; }
          50% { transform: scale(1.15); opacity: 1; }
          100% { transform: scale(0.95); opacity: 0.8; }
        }

        /* SCROLL REVEAL UTILITY */
        .reveal-on-scroll {
          opacity: 0;
          transform: translate3d(0, 32px, 0);
          transition: opacity 0.8s cubic-bezier(0.16, 1, 0.3, 1), transform 0.8s cubic-bezier(0.16, 1, 0.3, 1);
          will-change: opacity, transform;
        }

        .reveal-on-scroll.is-revealed {
          opacity: 1;
          transform: translate3d(0, 0, 0);
        }

        .delay-100 { transition-delay: 100ms; }
        .delay-200 { transition-delay: 200ms; }
        .delay-300 { transition-delay: 300ms; }
        .delay-400 { transition-delay: 400ms; }

        /* AMBIENT PARALLAX GLOW SYSTEM (GPU accelerated) */
        .ambient-glow-1 {
          position: absolute;
          width: 780px;
          height: 780px;
          border-radius: 50%;
          background: radial-gradient(circle, rgba(99, 102, 241, 0.22) 0%, rgba(79, 70, 229, 0) 70%);
          top: -240px;
          left: 50%;
          transform: translate3d(-50%, 0, 0);
          pointer-events: none;
          z-index: 1;
          animation: glowPulse 8s ease-in-out infinite;
          will-change: transform;
        }

        .ambient-glow-2 {
          position: absolute;
          width: 680px;
          height: 680px;
          border-radius: 50%;
          background: radial-gradient(circle, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0) 70%);
          top: 900px;
          right: -120px;
          pointer-events: none;
          z-index: 1;
          animation: glowPulse 10s ease-in-out infinite 2s;
          will-change: transform;
        }

        .ambient-glow-3 {
          position: absolute;
          width: 720px;
          height: 720px;
          border-radius: 50%;
          background: radial-gradient(circle, rgba(168, 85, 247, 0.16) 0%, rgba(147, 51, 234, 0) 70%);
          top: 2400px;
          left: -150px;
          pointer-events: none;
          z-index: 1;
          animation: glowPulse 12s ease-in-out infinite 4s;
          will-change: transform;
        }

        /* BACKGROUND SUBTLE GRID (PARALLAX LAYER) */
        .bg-grid-overlay {
          position: absolute;
          inset: 0;
          background-image:
            linear-gradient(to right, rgba(255, 255, 255, 0.035) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(255, 255, 255, 0.035) 1px, transparent 1px);
          background-size: 52px 52px;
          mask-image: radial-gradient(ellipse 80% 70% at 50% 20%, #000 60%, transparent 100%);
          pointer-events: none;
          z-index: 1;
          will-change: transform;
        }

        .landing-container {
          max-width: 1240px;
          margin: 0 auto;
          padding: 0 24px;
          position: relative;
          z-index: 10;
        }

        /* SECTION DIVIDERS & TRANSITIONS */
        .section-divider {
          height: 1px;
          width: 100%;
          max-width: 1000px;
          margin: 0 auto;
          background: linear-gradient(90deg, transparent 0%, rgba(99, 102, 241, 0.25) 50%, transparent 100%);
          position: relative;
        }

        .section-divider::after {
          content: "";
          position: absolute;
          top: -3px;
          left: 50%;
          transform: translateX(-50%);
          width: 90px;
          height: 7px;
          background: radial-gradient(ellipse at center, rgba(99, 102, 241, 0.8) 0%, transparent 70%);
        }

        /* FLOATING NAVBAR */
        .landing-nav-wrapper {
          position: sticky;
          top: 16px;
          z-index: 100;
          padding: 0 24px;
          margin-bottom: 24px;
        }

        .landing-nav {
          max-width: 1240px;
          margin: 0 auto;
          display: flex;
          align-items: center;
          justify-content: space-between;
          background: rgba(13, 17, 28, 0.78);
          backdrop-filter: blur(20px);
          -webkit-backdrop-filter: blur(20px);
          border: 1px solid rgba(255, 255, 255, 0.1);
          border-radius: 18px;
          padding: 12px 20px;
          box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
          transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }

        .landing-nav:hover {
          border-color: rgba(99, 102, 241, 0.35);
          box-shadow: 0 14px 40px -10px rgba(99, 102, 241, 0.2);
        }

        .landing-brand {
          display: flex;
          align-items: center;
          gap: 12px;
          cursor: pointer;
          text-decoration: none;
        }

        .landing-brand-logo {
          width: 38px;
          height: 38px;
          border-radius: 11px;
          background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #06b6d4 100%);
          display: flex;
          align-items: center;
          justify-content: center;
          color: #ffffff;
          box-shadow: 0 4px 14px rgba(79, 70, 229, 0.4);
          transition: transform 0.25s ease;
        }

        .landing-brand:hover .landing-brand-logo {
          transform: rotate(-6deg) scale(1.05);
        }

        .landing-brand-name {
          font-size: 19px;
          font-weight: 800;
          color: #ffffff;
          letter-spacing: -0.4px;
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .landing-brand-tag {
          font-size: 10px;
          font-weight: 700;
          background: rgba(79, 70, 229, 0.2);
          color: #a5b4fc;
          border: 1px solid rgba(99, 102, 241, 0.4);
          padding: 2px 7px;
          border-radius: 6px;
          letter-spacing: 0.5px;
        }

        .nav-links {
          display: flex;
          align-items: center;
          gap: 26px;
        }

        .nav-link {
          color: #94a3b8;
          text-decoration: none;
          font-size: 14px;
          font-weight: 600;
          transition: color 0.2s ease, transform 0.2s ease;
          cursor: pointer;
          display: inline-block;
        }

        .nav-link:hover {
          color: #ffffff;
          transform: translateY(-1px);
        }

        .nav-actions {
          display: flex;
          align-items: center;
          gap: 12px;
        }

        .btn-ghost-nav {
          background: transparent;
          border: none;
          color: #cbd5e1;
          font-size: 14px;
          font-weight: 600;
          padding: 8px 14px;
          border-radius: 10px;
          cursor: pointer;
          transition: all 0.2s ease;
        }

        .btn-ghost-nav:hover {
          color: #ffffff;
          background: rgba(255, 255, 255, 0.08);
        }

        .btn-demo-nav {
          background: rgba(16, 185, 129, 0.12);
          border: 1px solid rgba(16, 185, 129, 0.35);
          color: #34d399;
          font-size: 13px;
          font-weight: 700;
          padding: 8px 14px;
          border-radius: 10px;
          display: flex;
          align-items: center;
          gap: 6px;
          cursor: pointer;
          transition: all 0.2s ease;
        }

        .btn-demo-nav:hover {
          background: rgba(16, 185, 129, 0.24);
          border-color: #34d399;
          transform: translateY(-2px);
          box-shadow: 0 4px 14px rgba(16, 185, 129, 0.25);
        }

        .btn-primary-nav {
          background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%);
          border: 1px solid rgba(255, 255, 255, 0.18);
          color: #ffffff;
          font-size: 13px;
          font-weight: 700;
          padding: 8px 18px;
          border-radius: 10px;
          display: flex;
          align-items: center;
          gap: 6px;
          cursor: pointer;
          box-shadow: 0 4px 14px rgba(79, 70, 229, 0.4);
          transition: all 0.25s ease;
          position: relative;
          overflow: hidden;
        }

        .btn-primary-nav::after {
          content: "";
          position: absolute;
          top: 0;
          left: 0;
          width: 50%;
          height: 100%;
          background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.25), transparent);
          transform: translateX(-150%) skewX(-20deg);
        }

        .btn-primary-nav:hover::after {
          animation: shimmerSwipe 0.8s ease;
        }

        .btn-primary-nav:hover {
          background: linear-gradient(135deg, #4338ca 0%, #4f46e5 100%);
          transform: translateY(-2px);
          box-shadow: 0 6px 20px rgba(79, 70, 229, 0.6);
        }

        /* HERO SECTION (STAGGERED ENTRANCE FADE-IN) */
        .hero-section {
          padding: 40px 0 60px 0;
          text-align: center;
          position: relative;
        }

        .hero-announcement {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 6px 16px;
          border-radius: 999px;
          background: rgba(99, 102, 241, 0.12);
          border: 1px solid rgba(99, 102, 241, 0.35);
          color: #a5b4fc;
          font-size: 12px;
          font-weight: 700;
          letter-spacing: 0.5px;
          margin-bottom: 24px;
          box-shadow: 0 0 20px rgba(99, 102, 241, 0.2);
          animation: heroEntrance 0.8s cubic-bezier(0.16, 1, 0.3, 1) 0.05s backwards;
          cursor: pointer;
          transition: transform 0.2s ease, border-color 0.2s ease;
        }

        .hero-announcement:hover {
          transform: scale(1.03);
          border-color: #818cf8;
        }

        .hero-title {
          font-size: 62px;
          font-weight: 800;
          line-height: 1.1;
          letter-spacing: -1.6px;
          color: #ffffff;
          max-width: 980px;
          margin: 0 auto 22px auto;
          animation: heroEntrance 0.85s cubic-bezier(0.16, 1, 0.3, 1) 0.15s backwards;
        }

        .hero-gradient-text {
          background: linear-gradient(135deg, #38bdf8 0%, #818cf8 40%, #c084fc 80%, #f472b6 100%);
          -webkit-background-clip: text;
          -webkit-text-fill-color: transparent;
        }

        .hero-subtitle {
          font-size: 18px;
          line-height: 1.6;
          color: #94a3b8;
          max-width: 720px;
          margin: 0 auto 36px auto;
          font-weight: 400;
          animation: heroEntrance 0.85s cubic-bezier(0.16, 1, 0.3, 1) 0.25s backwards;
        }

        .hero-cta-group {
          display: flex;
          align-items: center;
          justify-content: center;
          gap: 16px;
          flex-wrap: wrap;
          margin-bottom: 24px;
          animation: heroEntrance 0.85s cubic-bezier(0.16, 1, 0.3, 1) 0.35s backwards;
        }

        .btn-hero-primary {
          background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%);
          color: #ffffff;
          font-size: 16px;
          font-weight: 700;
          padding: 14px 32px;
          border-radius: 12px;
          border: 1px solid rgba(255, 255, 255, 0.25);
          display: inline-flex;
          align-items: center;
          gap: 10px;
          cursor: pointer;
          box-shadow: 0 10px 30px rgba(79, 70, 229, 0.45);
          transition: all 0.25s ease;
          position: relative;
          overflow: hidden;
        }

        .btn-hero-primary::after {
          content: "";
          position: absolute;
          top: 0;
          left: 0;
          width: 50%;
          height: 100%;
          background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.3), transparent);
          transform: translateX(-150%) skewX(-20deg);
        }

        .btn-hero-primary:hover::after {
          animation: shimmerSwipe 0.8s ease;
        }

        .btn-hero-primary:hover {
          transform: translateY(-3px) scale(1.02);
          box-shadow: 0 16px 45px rgba(79, 70, 229, 0.65);
        }

        .btn-hero-secondary {
          background: rgba(15, 23, 42, 0.8);
          color: #f1f5f9;
          font-size: 16px;
          font-weight: 700;
          padding: 14px 28px;
          border-radius: 12px;
          border: 1px solid rgba(255, 255, 255, 0.14);
          display: inline-flex;
          align-items: center;
          gap: 10px;
          cursor: pointer;
          transition: all 0.25s ease;
          backdrop-filter: blur(10px);
        }

        .btn-hero-secondary:hover {
          background: rgba(30, 41, 59, 0.95);
          border-color: rgba(255, 255, 255, 0.3);
          transform: translateY(-3px);
          box-shadow: 0 10px 25px rgba(0, 0, 0, 0.4);
        }

        .hero-trust-strip {
          display: flex;
          align-items: center;
          justify-content: center;
          gap: 22px;
          flex-wrap: wrap;
          font-size: 13px;
          color: #64748b;
          animation: heroEntrance 0.85s cubic-bezier(0.16, 1, 0.3, 1) 0.45s backwards;
        }

        .trust-item {
          display: flex;
          align-items: center;
          gap: 6px;
        }

        /* ==========================================================
           HIGH-IMPACT STATS SHOWCASE STRIP (ANIMATED COUNTERS)
        ========================================================== */
        .stats-bar-section {
          padding: 20px 0 45px 0;
          position: relative;
          z-index: 10;
        }

        .stats-bar-grid {
          display: grid;
          grid-template-columns: repeat(4, 1fr);
          gap: 16px;
          background: rgba(13, 18, 31, 0.75);
          backdrop-filter: blur(20px);
          -webkit-backdrop-filter: blur(20px);
          border: 1px solid rgba(255, 255, 255, 0.09);
          border-radius: 20px;
          padding: 24px 28px;
          box-shadow: 0 20px 50px -10px rgba(0, 0, 0, 0.6);
        }

        .stats-bar-card {
          display: flex;
          align-items: center;
          gap: 16px;
          border-right: 1px solid rgba(255, 255, 255, 0.08);
          padding-right: 18px;
          transition: transform 0.25s ease;
        }

        .stats-bar-card:last-child {
          border-right: none;
          padding-right: 0;
        }

        .stats-bar-card:hover {
          transform: translateY(-2px);
        }

        .stats-bar-icon-wrap {
          width: 44px;
          height: 44px;
          border-radius: 12px;
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
        }

        .stats-bar-number {
          font-size: 26px;
          font-weight: 800;
          color: #ffffff;
          line-height: 1.1;
          letter-spacing: -0.5px;
        }

        .stats-bar-label {
          font-size: 13px;
          font-weight: 700;
          color: #e2e8f0;
          margin-top: 3px;
        }

        .stats-bar-subtext {
          font-size: 11px;
          color: #64748b;
          margin-top: 2px;
        }

        /* ==========================================================
           INTERACTIVE HERO DASHBOARD PREVIEW (EXPANDED STUDIO MOCKUP)
        ========================================================== */
        .hero-mockup-wrapper {
          margin-top: 40px;
          position: relative;
          animation: heroEntrance 0.95s cubic-bezier(0.16, 1, 0.3, 1) 0.55s backwards;
        }

        .mockup-glow {
          position: absolute;
          inset: -2px;
          background: linear-gradient(180deg, rgba(99, 102, 241, 0.35) 0%, rgba(16, 185, 129, 0.15) 50%, transparent 100%);
          border-radius: 22px;
          filter: blur(14px);
          z-index: 1;
        }

        .hero-mockup {
          position: relative;
          z-index: 2;
          background: #0d121f;
          border: 1px solid rgba(255, 255, 255, 0.12);
          border-radius: 20px;
          box-shadow:
            0 25px 70px -15px rgba(0, 0, 0, 0.8),
            0 0 0 1px rgba(255, 255, 255, 0.05);
          overflow: hidden;
          text-align: left;
        }

        .mockup-titlebar {
          background: #090d16;
          border-bottom: 1px solid rgba(255, 255, 255, 0.08);
          padding: 12px 20px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 12px;
        }

        .mockup-dots {
          display: flex;
          gap: 8px;
        }

        .mockup-dot {
          width: 11px;
          height: 11px;
          border-radius: 50%;
        }

        .dot-red { background: #ef4444; }
        .dot-yellow { background: #eab308; }
        .dot-green { background: #22c55e; }

        .mockup-tabs {
          display: flex;
          gap: 6px;
          background: rgba(255, 255, 255, 0.04);
          padding: 4px;
          border-radius: 10px;
          border: 1px solid rgba(255, 255, 255, 0.06);
        }

        .mockup-tab-btn {
          background: transparent;
          border: none;
          color: #94a3b8;
          font-size: 12px;
          font-weight: 600;
          padding: 6px 14px;
          border-radius: 8px;
          cursor: pointer;
          transition: all 0.2s ease;
          display: flex;
          align-items: center;
          gap: 6px;
        }

        .mockup-tab-btn:hover {
          color: #ffffff;
        }

        .mockup-tab-btn.active {
          background: #1e293b;
          color: #ffffff;
          box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3);
        }

        .mockup-status {
          display: flex;
          align-items: center;
          gap: 8px;
          font-size: 11px;
          color: #64748b;
          font-family: 'JetBrains Mono', monospace;
        }

        .status-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          background: #22c55e;
          box-shadow: 0 0 8px #22c55e;
          animation: pingIndicator 2.5s ease-in-out infinite;
        }

        .mockup-body {
          padding: 22px;
          background: radial-gradient(circle at 50% 0%, rgba(30, 41, 59, 0.4) 0%, transparent 80%);
        }

        /* INTERACTIVE CONTROL TOOLBAR (Time Horizon, Chart Style & Radar) */
        .mockup-controls-bar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          background: rgba(15, 23, 42, 0.6);
          border: 1px solid rgba(255, 255, 255, 0.07);
          border-radius: 12px;
          padding: 8px 14px;
          margin-bottom: 18px;
          flex-wrap: wrap;
          gap: 12px;
        }

        .controls-group {
          display: flex;
          align-items: center;
          gap: 6px;
        }

        .control-pill-btn {
          background: transparent;
          border: 1px solid transparent;
          color: #94a3b8;
          font-size: 11px;
          font-weight: 700;
          padding: 4px 10px;
          border-radius: 6px;
          cursor: pointer;
          transition: all 0.15s ease;
        }

        .control-pill-btn:hover {
          color: #ffffff;
          background: rgba(255, 255, 255, 0.06);
        }

        .control-pill-btn.active {
          background: rgba(99, 102, 241, 0.25);
          color: #a5b4fc;
          border-color: rgba(99, 102, 241, 0.5);
          box-shadow: 0 0 10px rgba(99, 102, 241, 0.2);
        }

        .radar-toggle-btn {
          background: rgba(245, 158, 11, 0.12);
          border: 1px solid rgba(245, 158, 11, 0.35);
          color: #fbbf24;
          font-size: 11px;
          font-weight: 700;
          padding: 4px 11px;
          border-radius: 6px;
          cursor: pointer;
          display: flex;
          align-items: center;
          gap: 6px;
          transition: all 0.2s ease;
        }

        .radar-toggle-btn.active {
          background: rgba(245, 158, 11, 0.25);
          border-color: #f59e0b;
          box-shadow: 0 0 12px rgba(245, 158, 11, 0.3);
        }

        /* INTERACTIVE METRIC CARDS STRIP */
        .mockup-meta-strip {
          display: grid;
          grid-template-columns: repeat(4, 1fr);
          gap: 12px;
          margin-bottom: 18px;
        }

        .mockup-metric-card {
          background: rgba(15, 23, 42, 0.6);
          border: 1px solid rgba(255, 255, 255, 0.08);
          border-radius: 12px;
          padding: 12px 14px;
          transition: all 0.2s ease;
          cursor: pointer;
          position: relative;
        }

        .mockup-metric-card:hover {
          border-color: rgba(99, 102, 241, 0.45);
          transform: translateY(-2px);
          background: rgba(20, 30, 55, 0.7);
        }

        .mockup-metric-card.active {
          border-color: #6366f1;
          background: rgba(99, 102, 241, 0.12);
          box-shadow: 0 0 15px rgba(99, 102, 241, 0.25);
        }

        .mockup-metric-label {
          font-size: 11px;
          font-weight: 700;
          color: #64748b;
          text-transform: uppercase;
          letter-spacing: 0.5px;
          margin-bottom: 4px;
          display: flex;
          align-items: center;
          justify-content: space-between;
        }

        .mockup-metric-val {
          font-size: 20px;
          font-weight: 800;
          color: #ffffff;
        }

        .mockup-metric-sub {
          font-size: 11px;
          font-weight: 600;
          margin-top: 4px;
          display: flex;
          align-items: center;
          gap: 4px;
        }

        .text-green { color: #34d399; }
        .text-indigo { color: #818cf8; }
        .text-purple { color: #c084fc; }
        .text-amber { color: #fbbf24; }

        .mockup-chart-container {
          background: rgba(15, 23, 42, 0.45);
          border: 1px solid rgba(255, 255, 255, 0.08);
          border-radius: 14px;
          padding: 18px;
          position: relative;
        }

        .mockup-chart-header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 14px;
          flex-wrap: wrap;
          gap: 10px;
        }

        .mockup-chart-title {
          font-size: 13px;
          font-weight: 700;
          color: #e2e8f0;
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .mockup-badge {
          background: rgba(99, 102, 241, 0.15);
          color: #818cf8;
          border: 1px solid rgba(99, 102, 241, 0.3);
          font-size: 11px;
          padding: 2px 8px;
          border-radius: 6px;
          font-weight: 600;
        }

        /* OUTLIER ANOMALY RADAR ALERT BANNER */
        .anomaly-alert-banner {
          background: rgba(239, 68, 68, 0.09);
          border: 1px solid rgba(239, 68, 68, 0.28);
          border-radius: 10px;
          padding: 10px 14px;
          margin-top: 14px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          font-size: 12px;
          color: #fca5a5;
        }

        /* MARQUEE LOGOS SECTION */
        .marquee-section {
          padding: 45px 0;
          text-align: center;
          border-top: 1px solid rgba(255, 255, 255, 0.06);
          border-bottom: 1px solid rgba(255, 255, 255, 0.06);
          margin: 30px 0;
        }

        .marquee-title {
          font-size: 12px;
          font-weight: 700;
          letter-spacing: 1.5px;
          text-transform: uppercase;
          color: #64748b;
          margin-bottom: 24px;
        }

        .marquee-grid {
          display: flex;
          align-items: center;
          justify-content: center;
          gap: 24px;
          flex-wrap: wrap;
        }

        .marquee-pill {
          display: flex;
          align-items: center;
          gap: 9px;
          background: rgba(255, 255, 255, 0.03);
          border: 1px solid rgba(255, 255, 255, 0.07);
          padding: 10px 18px;
          border-radius: 12px;
          color: #94a3b8;
          font-size: 14px;
          font-weight: 600;
          transition: all 0.25s ease;
          cursor: default;
        }

        .marquee-pill:hover {
          color: #ffffff;
          border-color: rgba(99, 102, 241, 0.4);
          background: rgba(99, 102, 241, 0.08);
          transform: translateY(-3px);
          box-shadow: 0 8px 20px rgba(99, 102, 241, 0.18);
        }

        /* ==========================================================
           BENTO GRID ARCHITECTURE (SPOTLIGHT HOVER EFFECTS)
        ========================================================== */
        .bento-section {
          padding: 70px 0;
        }

        .section-header {
          text-align: center;
          margin-bottom: 45px;
        }

        .section-tag {
          font-size: 12px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 1px;
          color: #818cf8;
          margin-bottom: 10px;
        }

        .section-title {
          font-size: 38px;
          font-weight: 800;
          letter-spacing: -0.8px;
          color: #ffffff;
          margin-bottom: 14px;
        }

        .section-subtitle {
          font-size: 16px;
          color: #94a3b8;
          max-width: 600px;
          margin: 0 auto;
          line-height: 1.6;
        }

        .bento-grid {
          display: grid;
          grid-template-columns: repeat(12, 1fr);
          gap: 22px;
        }

        .bento-card {
          background: #0d121f;
          border: 1px solid rgba(255, 255, 255, 0.08);
          border-radius: 20px;
          padding: 28px;
          position: relative;
          overflow: hidden;
          transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
          box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
        }

        /* Interactive Cursor Spotlight effect on Bento Cards */
        .bento-card::before {
          content: "";
          position: absolute;
          inset: 0;
          background: radial-gradient(400px circle at var(--mouse-x, 50%) var(--mouse-y, 50%), rgba(99, 102, 241, 0.12), transparent 70%);
          opacity: 0;
          transition: opacity 0.3s ease;
          pointer-events: none;
          border-radius: inherit;
        }

        .bento-card:hover::before {
          opacity: 1;
        }

        .bento-card:hover {
          border-color: rgba(99, 102, 241, 0.4);
          transform: translateY(-4px);
          box-shadow: 0 18px 45px rgba(99, 102, 241, 0.2);
        }

        .bento-card-8 { grid-column: span 8; }
        .bento-card-4 { grid-column: span 4; }
        .bento-card-6 { grid-column: span 6; }

        .bento-icon {
          width: 44px;
          height: 44px;
          border-radius: 12px;
          display: flex;
          align-items: center;
          justify-content: center;
          margin-bottom: 20px;
          transition: transform 0.25s ease;
        }

        .bento-card:hover .bento-icon {
          transform: scale(1.08) rotate(-4deg);
        }

        .icon-indigo { background: rgba(99, 102, 241, 0.15); color: #818cf8; border: 1px solid rgba(99, 102, 241, 0.3); }
        .icon-emerald { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
        .icon-cyan { background: rgba(6, 182, 212, 0.15); color: #22d3ee; border: 1px solid rgba(6, 182, 212, 0.3); }
        .icon-purple { background: rgba(168, 85, 247, 0.15); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.3); }

        .bento-title {
          font-size: 20px;
          font-weight: 700;
          color: #ffffff;
          margin-bottom: 8px;
        }

        .bento-desc {
          font-size: 14px;
          color: #94a3b8;
          line-height: 1.6;
          margin-bottom: 20px;
        }

        .source-pill-row {
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
        }

        .source-pill {
          display: flex;
          align-items: center;
          gap: 6px;
          padding: 6px 12px;
          background: rgba(255, 255, 255, 0.04);
          border: 1px solid rgba(255, 255, 255, 0.08);
          border-radius: 8px;
          font-size: 12px;
          font-weight: 600;
          color: #cbd5e1;
          transition: all 0.2s ease;
        }

        .source-pill:hover {
          background: rgba(255, 255, 255, 0.08);
          border-color: rgba(99, 102, 241, 0.3);
          transform: translateY(-1px);
        }

        /* ==========================================================
           INTERACTIVE PLAYGROUND
        ========================================================== */
        .playground-section {
          padding: 70px 0;
          background: linear-gradient(180deg, transparent 0%, rgba(13, 18, 31, 0.6) 50%, transparent 100%);
        }

        .playground-box {
          background: #0a0f1c;
          border: 1px solid rgba(255, 255, 255, 0.1);
          border-radius: 20px;
          padding: 28px;
          box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
          position: relative;
        }

        .playground-nav {
          display: flex;
          gap: 12px;
          margin-bottom: 24px;
          border-bottom: 1px solid rgba(255, 255, 255, 0.08);
          padding-bottom: 16px;
          flex-wrap: wrap;
        }

        .playground-tab-btn {
          background: rgba(255, 255, 255, 0.04);
          border: 1px solid rgba(255, 255, 255, 0.08);
          color: #94a3b8;
          padding: 10px 18px;
          border-radius: 10px;
          font-size: 13px;
          font-weight: 700;
          cursor: pointer;
          transition: all 0.2s ease;
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .playground-tab-btn:hover {
          color: #ffffff;
          background: rgba(255, 255, 255, 0.08);
        }

        .playground-tab-btn.active {
          background: rgba(99, 102, 241, 0.2);
          border-color: #6366f1;
          color: #ffffff;
          box-shadow: 0 0 15px rgba(99, 102, 241, 0.3);
        }

        /* ==========================================================
           REDESIGNED PROFESSIONAL COMPARISON TABLE
        ========================================================== */
        .comparison-section {
          padding: 80px 0 90px 0;
          position: relative;
        }

        .comparison-table-wrap {
          overflow-x: auto;
          background: #090d16;
          border: 1px solid rgba(255, 255, 255, 0.1);
          border-radius: 20px;
          box-shadow:
            0 25px 60px -15px rgba(0, 0, 0, 0.75),
            0 0 0 1px rgba(255, 255, 255, 0.04);
          position: relative;
          -webkit-overflow-scrolling: touch;
        }

        /* Custom Dark Scrollbar */
        .comparison-table-wrap::-webkit-scrollbar {
          height: 8px;
        }
        .comparison-table-wrap::-webkit-scrollbar-track {
          background: rgba(13, 18, 31, 0.8);
          border-radius: 4px;
        }
        .comparison-table-wrap::-webkit-scrollbar-thumb {
          background: rgba(99, 102, 241, 0.35);
          border-radius: 4px;
        }
        .comparison-table-wrap::-webkit-scrollbar-thumb:hover {
          background: rgba(99, 102, 241, 0.55);
        }

        .comparison-mobile-hint {
          display: none;
          align-items: center;
          gap: 6px;
          font-size: 11px;
          color: #94a3b8;
          padding: 8px 16px;
          background: rgba(99, 102, 241, 0.08);
          border-bottom: 1px solid rgba(255, 255, 255, 0.06);
          justify-content: center;
        }

        @media (max-width: 900px) {
          .comparison-mobile-hint {
            display: flex;
          }
        }

        .comparison-table {
          width: 100%;
          min-width: 860px;
          border-collapse: separate;
          border-spacing: 0;
          text-align: left;
          font-size: 14px;
        }

        /* STICKY HEADER */
        .comparison-table thead th {
          position: sticky;
          top: 0;
          z-index: 25;
          background: rgba(9, 13, 22, 0.96);
          backdrop-filter: blur(20px);
          -webkit-backdrop-filter: blur(20px);
          border-bottom: 1px solid rgba(255, 255, 255, 0.12);
          padding: 22px 24px;
          vertical-align: bottom;
          box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
        }

        .comparison-col-header-title {
          font-size: 16px;
          font-weight: 800;
          color: #ffffff;
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .comparison-col-header-sub {
          font-size: 12px;
          font-weight: 500;
          color: #64748b;
          margin-top: 4px;
        }

        /* HIGHLIGHT DATALYZE COLUMN IN HEADER */
        .comparison-table thead th.col-datalyze-header {
          background: linear-gradient(180deg, rgba(79, 70, 229, 0.22) 0%, rgba(9, 13, 22, 0.98) 100%);
          border-left: 1.5px solid rgba(99, 102, 241, 0.5);
          border-right: 1.5px solid rgba(99, 102, 241, 0.5);
          border-top: 3px solid #6366f1;
          box-shadow: 0 0 25px rgba(99, 102, 241, 0.2);
          position: sticky;
          top: 0;
          z-index: 26;
        }

        .datalyze-rec-badge {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          background: linear-gradient(135deg, #4f46e5 0%, #06b6d4 100%);
          color: #ffffff;
          font-size: 10px;
          font-weight: 800;
          text-transform: uppercase;
          letter-spacing: 0.6px;
          padding: 3px 9px;
          border-radius: 999px;
          margin-bottom: 8px;
          box-shadow: 0 2px 10px rgba(79, 70, 229, 0.5);
        }

        /* ALTERNATING ROW COLORS */
        .comparison-table tbody tr:nth-child(even) {
          background: rgba(255, 255, 255, 0.02);
        }
        .comparison-table tbody tr:nth-child(odd) {
          background: transparent;
        }

        /* HIGHLIGHT DATALYZE COLUMN IN BODY */
        .comparison-table td.col-datalyze {
          background: rgba(99, 102, 241, 0.05);
          border-left: 1.5px solid rgba(99, 102, 241, 0.35);
          border-right: 1.5px solid rgba(99, 102, 241, 0.35);
          position: relative;
        }

        .comparison-table tbody tr:nth-child(even) td.col-datalyze {
          background: rgba(99, 102, 241, 0.075);
        }

        /* ANIMATED HOVER INTERACTION */
        .comparison-table tbody tr {
          transition: background 0.22s cubic-bezier(0.16, 1, 0.3, 1), transform 0.22s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .comparison-table tbody tr:hover {
          background: rgba(255, 255, 255, 0.045);
        }

        .comparison-table tbody tr:hover td.col-datalyze {
          background: rgba(99, 102, 241, 0.15) !important;
          box-shadow: inset 0 0 20px rgba(99, 102, 241, 0.2);
        }

        .comparison-table tbody tr:hover .feature-icon-wrap {
          transform: scale(1.1) rotate(-4deg);
          border-color: rgba(99, 102, 241, 0.5);
          box-shadow: 0 4px 12px rgba(99, 102, 241, 0.25);
        }

        /* TABLE CELLS */
        .comparison-table td {
          padding: 20px 24px;
          border-bottom: 1px solid rgba(255, 255, 255, 0.06);
          vertical-align: top;
        }

        .comparison-table tr:last-child td {
          border-bottom: none;
        }

        /* FEATURE INFO (COLUMN 1) */
        .feature-cell {
          display: flex;
          align-items: flex-start;
          gap: 14px;
        }

        .feature-icon-wrap {
          width: 40px;
          height: 40px;
          border-radius: 11px;
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
          transition: all 0.25s ease;
          border: 1px solid rgba(255, 255, 255, 0.08);
        }

        .feature-category {
          font-size: 10px;
          font-weight: 800;
          letter-spacing: 0.8px;
          color: #818cf8;
          text-transform: uppercase;
          margin-bottom: 3px;
        }

        .feature-name {
          font-size: 15px;
          font-weight: 700;
          color: #ffffff;
          margin-bottom: 4px;
        }

        .feature-desc {
          font-size: 12px;
          color: #94a3b8;
          line-height: 1.5;
          max-width: 320px;
        }

        /* LEGACY BI CELL (COLUMN 2) */
        .cell-content-legacy {
          display: flex;
          flex-direction: column;
          gap: 6px;
        }

        .legacy-title-row {
          display: flex;
          align-items: center;
          gap: 8px;
          font-size: 14px;
          font-weight: 600;
          color: #cbd5e1;
        }

        .legacy-badge {
          display: inline-flex;
          align-items: center;
          gap: 4px;
          background: rgba(239, 68, 68, 0.1);
          color: #f87171;
          border: 1px solid rgba(239, 68, 68, 0.25);
          font-size: 10px;
          font-weight: 700;
          padding: 2px 7px;
          border-radius: 6px;
          width: fit-content;
        }

        .cell-subtext-muted {
          font-size: 12px;
          color: #64748b;
          line-height: 1.5;
        }

        /* DATALYZE CELL (COLUMN 3) */
        .cell-content-datalyze {
          display: flex;
          flex-direction: column;
          gap: 6px;
        }

        .datalyze-title-row {
          display: flex;
          align-items: center;
          gap: 8px;
          font-size: 14px;
          font-weight: 800;
          color: #ffffff;
        }

        .datalyze-advantage-badge {
          display: inline-flex;
          align-items: center;
          gap: 4px;
          background: rgba(16, 185, 129, 0.14);
          color: #34d399;
          border: 1px solid rgba(16, 185, 129, 0.35);
          font-size: 10px;
          font-weight: 700;
          padding: 2px 8px;
          border-radius: 6px;
          width: fit-content;
          box-shadow: 0 0 10px rgba(16, 185, 129, 0.15);
        }

        .cell-subtext-datalyze {
          font-size: 12px;
          color: #cbd5e1;
          line-height: 1.5;
        }

        /* TABLE FOOTER CALLOUT BAR */
        .comparison-footer-bar {
          background: linear-gradient(90deg, rgba(13, 18, 31, 0.95) 0%, rgba(30, 27, 75, 0.5) 100%);
          border-top: 1px solid rgba(255, 255, 255, 0.1);
          padding: 18px 24px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 16px;
        }

        .comparison-footer-text {
          font-size: 14px;
          color: #cbd5e1;
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .comparison-footer-actions {
          display: flex;
          align-items: center;
          gap: 12px;
        }

        /* SECURITY CARDS */
        .security-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
          gap: 18px;
          margin-top: 36px;
        }

        .security-item {
          background: #0d121f;
          border: 1px solid rgba(255, 255, 255, 0.08);
          border-radius: 14px;
          padding: 20px;
          display: flex;
          align-items: flex-start;
          gap: 14px;
          transition: transform 0.25s ease, border-color 0.25s ease;
        }

        .security-item:hover {
          transform: translateY(-3px);
          border-color: rgba(99, 102, 241, 0.35);
        }

        .security-title {
          font-size: 15px;
          font-weight: 700;
          color: #ffffff;
          margin-bottom: 4px;
        }

        .security-desc {
          font-size: 13px;
          color: #94a3b8;
          line-height: 1.5;
        }

        /* CONVERSION BANNER */
        .cta-banner-wrapper {
          padding: 80px 0;
        }

        .cta-banner {
          background: radial-gradient(circle at 50% 0%, #1e1b4b 0%, #0d121f 100%);
          border: 1px solid rgba(99, 102, 241, 0.35);
          border-radius: 24px;
          padding: 60px 40px;
          text-align: center;
          position: relative;
          overflow: hidden;
          box-shadow: 0 25px 60px -15px rgba(79, 70, 229, 0.35);
        }

        .cta-banner-title {
          font-size: 40px;
          font-weight: 800;
          color: #ffffff;
          letter-spacing: -0.8px;
          margin-bottom: 16px;
        }

        .cta-banner-subtitle {
          font-size: 17px;
          color: #cbd5e1;
          max-width: 600px;
          margin: 0 auto 32px auto;
          line-height: 1.6;
        }

        /* FOOTER */
        .landing-footer {
          border-top: 1px solid rgba(255, 255, 255, 0.08);
          padding: 60px 0 30px 0;
          background: #060910;
        }

        .footer-grid {
          display: grid;
          grid-template-columns: 2fr 1fr 1fr 1fr;
          gap: 40px;
          margin-bottom: 50px;
        }

        .footer-brand-desc {
          font-size: 14px;
          color: #64748b;
          line-height: 1.6;
          margin-top: 14px;
          max-width: 320px;
        }

        .footer-col-title {
          font-size: 13px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.5px;
          color: #e2e8f0;
          margin-bottom: 16px;
        }

        .footer-link-list {
          list-style: none;
          padding: 0;
          margin: 0;
          display: flex;
          flex-direction: column;
          gap: 10px;
        }

        .footer-link {
          color: #94a3b8;
          text-decoration: none;
          font-size: 14px;
          transition: color 0.15s ease;
        }

        .footer-link:hover {
          color: #ffffff;
        }

        .footer-bottom {
          display: flex;
          align-items: center;
          justify-content: space-between;
          border-top: 1px solid rgba(255, 255, 255, 0.05);
          padding-top: 24px;
          font-size: 13px;
          color: #64748b;
          flex-wrap: wrap;
          gap: 16px;
        }

        .status-badge {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          background: rgba(34, 197, 94, 0.1);
          color: #4ade80;
          border: 1px solid rgba(34, 197, 94, 0.25);
          padding: 4px 10px;
          border-radius: 20px;
          font-size: 12px;
          font-weight: 600;
        }

        /* RESPONSIVE */
        @media (max-width: 1024px) {
          .stats-bar-grid { grid-template-columns: repeat(2, 1fr); gap: 20px; }
          .stats-bar-card:nth-child(2) { border-right: none; }
        }

        @media (max-width: 900px) {
          .hero-title { font-size: 40px; }
          .bento-card-8, .bento-card-4, .bento-card-6 { grid-column: span 12; }
          .footer-grid { grid-template-columns: 1fr 1fr; }
          .nav-links { display: none; }
          .mockup-meta-strip { grid-template-columns: repeat(2, 1fr); }
        }

        @media (max-width: 640px) {
          .stats-bar-grid { grid-template-columns: 1fr; }
          .stats-bar-card { border-right: none; }
          .mockup-meta-strip { grid-template-columns: 1fr; }
        }
      `}</style>

      {/* AMBIENT PARALLAX GLOWS & GRID */}
      <div className="ambient-glow-1" />
      <div className="ambient-glow-2" />
      <div className="ambient-glow-3" />
      <div className="bg-grid-overlay" />

      {/* STICKY FLOATING NAVBAR */}
      <div className="landing-nav-wrapper">
        <nav className="landing-nav">
          <div className="landing-brand" onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}>
            <div className="landing-brand-logo">
              <BarChart3 size={20} />
            </div>
            <div className="landing-brand-name">
              DataLyze
              <span className="landing-brand-tag">B2B SaaS</span>
            </div>
          </div>

          <div className="nav-links">
            <a href="#platform" className="nav-link" onClick={(e) => scrollToSection(e, "platform")}>Platform</a>
            <a href="#stats" className="nav-link" onClick={(e) => scrollToSection(e, "stats")}>Proof</a>
            <a href="#preview" className="nav-link" onClick={(e) => scrollToSection(e, "preview")}>Studio Preview</a>
            <a href="#playground" className="nav-link" onClick={(e) => scrollToSection(e, "playground")}>Playground</a>
            <a href="#comparison" className="nav-link" onClick={(e) => scrollToSection(e, "comparison")}>Why DataLyze</a>
            <a href="#security" className="nav-link" onClick={(e) => scrollToSection(e, "security")}>Security</a>
          </div>

          <div className="nav-actions">
            {user ? (
              <button type="button" className="btn-primary-nav" onClick={onGoToStudio}>
                <span>Go to Studio</span>
                <ArrowRight size={14} />
              </button>
            ) : (
              <>
                <button type="button" className="btn-ghost-nav" onClick={onOpenLogin}>
                  Sign In
                </button>
                <button type="button" className="btn-demo-nav" onClick={onLaunchDemo} title="Launch instant demo session">
                  <Play size={13} fill="currentColor" />
                  <span>1-Click Demo</span>
                </button>
                <button type="button" className="btn-primary-nav" onClick={onOpenRegister}>
                  <span>Launch Studio</span>
                  <ArrowRight size={14} />
                </button>
              </>
            )}
          </div>
        </nav>
      </div>

      {/* ==========================================================
          HERO SECTION (FADE-IN ANIMATIONS)
      ========================================================== */}
      <section className="hero-section">
        <div className="landing-container">
          <div className="hero-announcement" onClick={() => scrollToSection({ preventDefault: () => {} }, "preview")}>
            <Sparkles size={14} style={{ color: "#38bdf8" }} />
            <span>AGENTIC ANALYTICS 2.0 • INTERACTIVE LIVE PREVIEW BELOW</span>
            <ChevronRight size={14} />
          </div>

          <h1 className="hero-title">
            From Raw Data to <br />
            <span className="hero-gradient-text">Executive Decisions in Seconds</span>
          </h1>

          <p className="hero-subtitle">
            Connect SQL databases, MongoDB, GitHub repos, or enterprise spreadsheets. DataLyze's autonomous AI agents cleanse, profile, isolate statistical anomalies, and synthesize interactive dashboards without code.
          </p>

          <div className="hero-cta-group">
            {user ? (
              <button type="button" className="btn-hero-primary" onClick={onGoToStudio}>
                <span>Enter Analytics Workspace</span>
                <ArrowRight size={18} />
              </button>
            ) : (
              <>
                <button type="button" className="btn-hero-primary" onClick={onOpenRegister}>
                  <span>Launch Live Studio Free</span>
                  <ArrowRight size={18} />
                </button>
                <button type="button" className="btn-hero-secondary" onClick={onLaunchDemo}>
                  <Play size={16} fill="currentColor" style={{ color: "#34d399" }} />
                  <span>Instant 1-Click Demo</span>
                </button>
              </>
            )}
          </div>

          <div className="hero-trust-strip">
            <div className="trust-item">
              <CheckCircle2 size={14} style={{ color: "#34d399" }} />
              <span>No credit card required</span>
            </div>
            <div className="trust-item">
              <CheckCircle2 size={14} style={{ color: "#34d399" }} />
              <span>100% In-Memory Processing</span>
            </div>
            <div className="trust-item">
              <CheckCircle2 size={14} style={{ color: "#34d399" }} />
              <span>Sub-second execution</span>
            </div>
          </div>

          {/* ==========================================================
              EXPANDED INTERACTIVE DASHBOARD PREVIEW
          ========================================================== */}
          <div className="hero-mockup-wrapper" id="preview">
            <div className="mockup-glow" />
            <div className="hero-mockup">
              {/* Titlebar */}
              <div className="mockup-titlebar">
                <div style={{ display: "flex", alignItems: "center", gap: "16px" }}>
                  <div className="mockup-dots">
                    <span className="mockup-dot dot-red" />
                    <span className="mockup-dot dot-yellow" />
                    <span className="mockup-dot dot-green" />
                  </div>
                  <span style={{ fontSize: "12px", color: "#64748b", fontFamily: "monospace" }}>
                    datalyze-studio // active_session_enterprise.db
                  </span>
                </div>

                <div className="mockup-tabs">
                  <button
                    type="button"
                    className={`mockup-tab-btn ${activeHeroTab === "kpi" ? "active" : ""}`}
                    onClick={() => setActiveHeroTab("kpi")}
                  >
                    <BarChart3 size={13} />
                    <span>Executive Studio</span>
                  </button>
                  <button
                    type="button"
                    className={`mockup-tab-btn ${activeHeroTab === "rationale" ? "active" : ""}`}
                    onClick={() => setActiveHeroTab("rationale")}
                  >
                    <Sparkles size={13} />
                    <span>AI Rationale</span>
                  </button>
                  <button
                    type="button"
                    className={`mockup-tab-btn ${activeHeroTab === "fabric" ? "active" : ""}`}
                    onClick={() => setActiveHeroTab("fabric")}
                  >
                    <Layers size={13} />
                    <span>Source Fabric</span>
                  </button>
                  <button
                    type="button"
                    className={`mockup-tab-btn ${activeHeroTab === "copilot" ? "active" : ""}`}
                    onClick={() => setActiveHeroTab("copilot")}
                  >
                    <Bot size={13} />
                    <span>AI Copilot</span>
                  </button>
                </div>

                <div className="mockup-status">
                  <span className="status-dot" />
                  <span>Agent Active</span>
                </div>
              </div>

              {/* Body */}
              <div className="mockup-body">
                {/* TAB 1: EXECUTIVE STUDIO */}
                {activeHeroTab === "kpi" && (
                  <div>
                    {/* Interactive Controls Bar */}
                    <div className="mockup-controls-bar">
                      <div className="controls-group">
                        <span style={{ fontSize: "11px", color: "#64748b", fontWeight: "700", textTransform: "uppercase", marginRight: "4px" }}>
                          Horizon:
                        </span>
                        {["7D", "30D", "90D", "YTD"].map((range) => (
                          <button
                            key={range}
                            type="button"
                            className={`control-pill-btn ${heroTimeRange === range ? "active" : ""}`}
                            onClick={() => setHeroTimeRange(range)}
                          >
                            {range}
                          </button>
                        ))}
                      </div>

                      <div className="controls-group">
                        <span style={{ fontSize: "11px", color: "#64748b", fontWeight: "700", textTransform: "uppercase", marginRight: "4px" }}>
                          Chart:
                        </span>
                        <button
                          type="button"
                          className={`control-pill-btn ${heroChartStyle === "area" ? "active" : ""}`}
                          onClick={() => setHeroChartStyle("area")}
                        >
                          Area
                        </button>
                        <button
                          type="button"
                          className={`control-pill-btn ${heroChartStyle === "bar" ? "active" : ""}`}
                          onClick={() => setHeroChartStyle("bar")}
                        >
                          Bar
                        </button>
                        <button
                          type="button"
                          className={`control-pill-btn ${heroChartStyle === "line" ? "active" : ""}`}
                          onClick={() => setHeroChartStyle("line")}
                        >
                          Line
                        </button>
                      </div>

                      <button
                        type="button"
                        className={`radar-toggle-btn ${highlightAnomalies ? "active" : ""}`}
                        onClick={() => setHighlightAnomalies(!highlightAnomalies)}
                        title="Toggle outlier anomaly markers on the timeline"
                      >
                        <Radio size={12} />
                        <span>{highlightAnomalies ? "Outliers Highlighted" : "Highlight Outliers"}</span>
                      </button>
                    </div>

                    {/* 4 Interactive Metric Cards */}
                    <div className="mockup-meta-strip">
                      <div
                        className={`mockup-metric-card ${heroMetric === "revenue" ? "active" : ""}`}
                        onClick={() => setHeroMetric("revenue")}
                      >
                        <div className="mockup-metric-label">
                          <span>Gross Revenue</span>
                          <TrendingUp size={13} style={{ color: "#818cf8" }} />
                        </div>
                        <div className="mockup-metric-val">
                          {currentHeroTimeline.kpis.revenue.display}
                        </div>
                        <div className="mockup-metric-sub text-green">
                          <span>{currentHeroTimeline.kpis.revenue.change}</span>
                          <span style={{ color: "#64748b" }}>{currentHeroTimeline.kpis.revenue.note}</span>
                        </div>
                      </div>

                      <div
                        className={`mockup-metric-card ${heroMetric === "users" ? "active" : ""}`}
                        onClick={() => setHeroMetric("users")}
                      >
                        <div className="mockup-metric-label">
                          <span>Active Profiles</span>
                          <Users size={13} style={{ color: "#38bdf8" }} />
                        </div>
                        <div className="mockup-metric-val">
                          {currentHeroTimeline.kpis.users.display}
                        </div>
                        <div className="mockup-metric-sub text-indigo">
                          <span>{currentHeroTimeline.kpis.users.change}</span>
                          <span style={{ color: "#64748b" }}>{currentHeroTimeline.kpis.users.note}</span>
                        </div>
                      </div>

                      <div
                        className={`mockup-metric-card ${heroMetric === "conversion" ? "active" : ""}`}
                        onClick={() => setHeroMetric("conversion")}
                      >
                        <div className="mockup-metric-label">
                          <span>Conversion Rate</span>
                          <Zap size={13} style={{ color: "#34d399" }} />
                        </div>
                        <div className="mockup-metric-val">
                          {currentHeroTimeline.kpis.conversion.display}
                        </div>
                        <div className="mockup-metric-sub text-green">
                          <span>{currentHeroTimeline.kpis.conversion.change}</span>
                          <span style={{ color: "#64748b" }}>{currentHeroTimeline.kpis.conversion.note}</span>
                        </div>
                      </div>

                      <div
                        className={`mockup-metric-card ${heroMetric === "anomalies" ? "active" : ""}`}
                        onClick={() => {
                          setHeroMetric("anomalies");
                          setHighlightAnomalies(true);
                        }}
                      >
                        <div className="mockup-metric-label">
                          <span>Outlier Alerts</span>
                          <AlertTriangle size={13} style={{ color: "#fbbf24" }} />
                        </div>
                        <div className="mockup-metric-val">
                          {currentHeroTimeline.kpis.anomalies.display}
                        </div>
                        <div className="mockup-metric-sub text-amber">
                          <span>{currentHeroTimeline.kpis.anomalies.change}</span>
                          <span style={{ color: "#64748b" }}>{currentHeroTimeline.kpis.anomalies.note}</span>
                        </div>
                      </div>
                    </div>

                    {/* Chart Container */}
                    <div className="mockup-chart-container">
                      <div className="mockup-chart-header">
                        <div className="mockup-chart-title">
                          <Activity size={16} style={{ color: getMetricColor() }} />
                          <span>
                            {heroMetric === "revenue" && "Quarterly Revenue Trajectory & Anomaly Inspection"}
                            {heroMetric === "users" && "User Activity & Cohort Concurrency Over Time"}
                            {heroMetric === "conversion" && "Checkout Funnel Conversion Efficiency Rate (%)"}
                            {heroMetric === "anomalies" && "Statistical Residuals & Outlier Distribution"}
                          </span>
                        </div>
                        <span className="mockup-badge">
                          {currentHeroTimeline.label} • In-Memory Studio
                        </span>
                      </div>

                      <div style={{ height: "230px", width: "100%" }}>
                        <ResponsiveContainer width="100%" height="100%">
                          {heroChartStyle === "area" ? (
                            <AreaChart data={currentHeroTimeline.data}>
                              <defs>
                                <linearGradient id="heroGradient" x1="0" y1="0" x2="0" y2="1">
                                  <stop offset="5%" stopColor={getMetricColor()} stopOpacity={0.45} />
                                  <stop offset="95%" stopColor={getMetricColor()} stopOpacity={0.0} />
                                </linearGradient>
                              </defs>
                              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                              <XAxis dataKey="label" stroke="#64748b" fontSize={11} />
                              <YAxis stroke="#64748b" fontSize={11} tickFormatter={(v) => heroMetric === "revenue" ? `$${v/1000}k` : heroMetric === "conversion" ? `${v}%` : v >= 1000 ? `${v/1000}k` : v} />
                              <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: "8px", fontSize: "12px", color: "#f8fafc" }} />
                              <Area type="monotone" dataKey={getMetricDataKey()} stroke={getMetricColor()} strokeWidth={3} fill="url(#heroGradient)" />
                            </AreaChart>
                          ) : heroChartStyle === "bar" ? (
                            <BarChart data={currentHeroTimeline.data}>
                              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                              <XAxis dataKey="label" stroke="#64748b" fontSize={11} />
                              <YAxis stroke="#64748b" fontSize={11} tickFormatter={(v) => heroMetric === "revenue" ? `$${v/1000}k` : heroMetric === "conversion" ? `${v}%` : v >= 1000 ? `${v/1000}k` : v} />
                              <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: "8px", fontSize: "12px", color: "#f8fafc" }} />
                              <Bar dataKey={getMetricDataKey()} fill={getMetricColor()} radius={[6, 6, 0, 0]} />
                            </BarChart>
                          ) : (
                            <LineChart data={currentHeroTimeline.data}>
                              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                              <XAxis dataKey="label" stroke="#64748b" fontSize={11} />
                              <YAxis stroke="#64748b" fontSize={11} tickFormatter={(v) => heroMetric === "revenue" ? `$${v/1000}k` : heroMetric === "conversion" ? `${v}%` : v >= 1000 ? `${v/1000}k` : v} />
                              <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: "8px", fontSize: "12px", color: "#f8fafc" }} />
                              <Line type="monotone" dataKey={getMetricDataKey()} stroke={getMetricColor()} strokeWidth={3} dot={{ r: 4, fill: getMetricColor() }} activeDot={{ r: 7 }} />
                            </LineChart>
                          )}
                        </ResponsiveContainer>
                      </div>

                      {/* Outlier Radar Highlight Strip */}
                      {highlightAnomalies && (
                        <div className="anomaly-alert-banner">
                          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                            <span style={{ width: "8px", height: "8px", borderRadius: "50%", background: "#ef4444", animation: "pulseRadar 1.8s infinite" }} />
                            <span>
                              <strong>Statistical Outlier Isolation:</strong> 2 data points exceed the 3.0σ standard threshold on this interval.
                            </span>
                          </div>
                          <span style={{ fontSize: "11px", color: "#f87171", cursor: "pointer", textDecoration: "underline" }} onClick={() => setActiveHeroTab("rationale")}>
                            Inspect Rationale →
                          </span>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* TAB 2: AI RATIONALE ENGINE */}
                {activeHeroTab === "rationale" && (
                  <div style={{ padding: "10px 0" }}>
                    <div style={{
                      background: "rgba(99, 102, 241, 0.08)",
                      border: "1px solid rgba(99, 102, 241, 0.25)",
                      borderRadius: "12px",
                      padding: "18px 20px",
                      marginBottom: "16px"
                    }}>
                      <div style={{ display: "flex", alignItems: "center", gap: "10px", marginBottom: "8px" }}>
                        <Sparkles size={16} style={{ color: "#a5b4fc" }} />
                        <span style={{ fontSize: "14px", fontWeight: "700", color: "#e0e7ff" }}>
                          Autonomous Decision Rationale Engine
                        </span>
                      </div>
                      <p style={{ margin: 0, fontSize: "13px", color: "#cbd5e1", lineHeight: "1.6" }}>
                        "The agent identified a +32.4% revenue surge in Q2. Regression analysis confirms this was driven primarily by <strong>enterprise contract renewals in the EMEA region</strong> (r=0.88 correlation). Outlier inspection isolated 3 anomalous transactions in week 7 that exceed 3σ threshold."
                      </p>
                    </div>

                    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "14px" }}>
                      <div style={{ background: "rgba(15, 23, 42, 0.5)", border: "1px solid rgba(255, 255, 255, 0.08)", borderRadius: "10px", padding: "14px" }}>
                        <div style={{ fontSize: "11px", color: "#34d399", fontWeight: "700", textTransform: "uppercase", marginBottom: "6px" }}>
                          ✓ Strategic Recommendation
                        </div>
                        <div style={{ fontSize: "13px", color: "#e2e8f0", lineHeight: "1.5" }}>
                          Scale infrastructure provisioning for EMEA customer segments ahead of projected Q3 usage growth.
                        </div>
                      </div>
                      <div style={{ background: "rgba(15, 23, 42, 0.5)", border: "1px solid rgba(255, 255, 255, 0.08)", borderRadius: "10px", padding: "14px" }}>
                        <div style={{ fontSize: "11px", color: "#f59e0b", fontWeight: "700", textTransform: "uppercase", marginBottom: "6px" }}>
                          ⚠ Anomaly Treatment
                        </div>
                        <div style={{ fontSize: "13px", color: "#e2e8f0", lineHeight: "1.5" }}>
                          Normalized 3 currency-conversion spikes to prevent skewing the median baseline forecast.
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {/* TAB 3: SOURCE FABRIC INTERACTIVE EXPLORER */}
                {activeHeroTab === "fabric" && (
                  <div style={{ padding: "6px 0" }}>
                    <div style={{ fontSize: "12px", color: "#94a3b8", marginBottom: "12px" }}>
                      Select any active data source to inspect real-time connection telemetry:
                    </div>

                    <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "10px", marginBottom: "16px" }}>
                      {Object.entries(FABRIC_NODES).map(([key, node]) => (
                        <div
                          key={key}
                          onClick={() => setSelectedFabricKey(key)}
                          style={{
                            background: selectedFabricKey === key ? "rgba(99, 102, 241, 0.18)" : "rgba(15, 23, 42, 0.6)",
                            border: `1px solid ${selectedFabricKey === key ? node.color : "rgba(255,255,255,0.08)"}`,
                            borderRadius: "10px",
                            padding: "12px",
                            cursor: "pointer",
                            transition: "all 0.2s ease"
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", gap: "8px", fontWeight: "700", color: node.color, marginBottom: "4px", fontSize: "13px" }}>
                            <node.icon size={15} />
                            <span>{node.name.split(" ")[0]}</span>
                          </div>
                          <div style={{ fontSize: "11px", color: "#94a3b8" }}>{node.rows}</div>
                        </div>
                      ))}
                    </div>

                    {/* Selected Node Detailed Inspector */}
                    <div style={{
                      background: "rgba(15, 23, 42, 0.75)",
                      border: "1px solid rgba(255, 255, 255, 0.1)",
                      borderRadius: "12px",
                      padding: "16px 20px"
                    }}>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "12px" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                          <currentFabric.icon size={16} style={{ color: currentFabric.color }} />
                          <span style={{ fontSize: "14px", fontWeight: "700", color: "#ffffff" }}>{currentFabric.name}</span>
                          <span style={{ fontSize: "11px", background: "rgba(255,255,255,0.06)", padding: "2px 8px", borderRadius: "6px", color: "#94a3b8" }}>
                            {currentFabric.type}
                          </span>
                        </div>
                        <div style={{ display: "flex", alignItems: "center", gap: "10px", fontSize: "12px" }}>
                          <span style={{ color: "#34d399", display: "flex", alignItems: "center", gap: "4px" }}>
                            <span style={{ width: "6px", height: "6px", borderRadius: "50%", background: "#34d399" }} />
                            {currentFabric.latency}
                          </span>
                          <span style={{ color: "#64748b" }}>•</span>
                          <span style={{ color: "#a5b4fc" }}>{currentFabric.security}</span>
                        </div>
                      </div>

                      <div style={{ fontSize: "12px", color: "#94a3b8", marginBottom: "8px" }}>
                        Detected Relational Schemas & Entities:
                      </div>
                      <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
                        {currentFabric.tables.map((t) => (
                          <span key={t} style={{ fontSize: "11px", fontFamily: "JetBrains Mono, monospace", background: "rgba(255,255,255,0.05)", border: "1px solid rgba(255,255,255,0.08)", padding: "3px 10px", borderRadius: "6px", color: "#cbd5e1" }}>
                            {t}
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {/* TAB 4: INTERACTIVE COPILOT SIMULATION */}
                {activeHeroTab === "copilot" && (
                  <div style={{ padding: "6px 0" }}>
                    <div style={{ fontSize: "12px", color: "#94a3b8", marginBottom: "10px" }}>
                      Click any suggested prompt to test live conversational data retrieval:
                    </div>

                    <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", marginBottom: "16px" }}>
                      {Object.entries(COPILOT_PREVIEWS).map(([key, item]) => (
                        <button
                          key={key}
                          type="button"
                          onClick={() => handleSelectCopilotQuestion(key)}
                          style={{
                            background: copilotQuestionKey === key ? "rgba(99, 102, 241, 0.25)" : "rgba(255, 255, 255, 0.04)",
                            border: `1px solid ${copilotQuestionKey === key ? "#6366f1" : "rgba(255,255,255,0.08)"}`,
                            color: copilotQuestionKey === key ? "#ffffff" : "#94a3b8",
                            padding: "6px 12px",
                            borderRadius: "8px",
                            fontSize: "12px",
                            fontWeight: "600",
                            cursor: "pointer",
                            transition: "all 0.15s ease"
                          }}
                        >
                          "{item.question}"
                        </button>
                      ))}
                    </div>

                    {/* Chat Bubble Simulation */}
                    <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
                      <div style={{ alignSelf: "flex-end", background: "#4f46e5", color: "#ffffff", padding: "10px 16px", borderRadius: "14px 14px 2px 14px", fontSize: "13px", maxWidth: "80%" }}>
                        {COPILOT_PREVIEWS[copilotQuestionKey].question}
                      </div>

                      <div style={{ alignSelf: "flex-start", background: "rgba(15, 23, 42, 0.8)", border: "1px solid rgba(255,255,255,0.1)", color: "#e2e8f0", padding: "14px 18px", borderRadius: "14px 14px 14px 2px", fontSize: "13px", maxWidth: "88%", lineHeight: "1.6" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "6px", color: "#818cf8", fontWeight: "700" }}>
                          <Bot size={15} />
                          <span>DataLyze Copilot (Grounded on Active Dataset)</span>
                          {copilotTyping && <span style={{ fontSize: "10px", color: "#94a3b8" }}>• Thinking...</span>}
                        </div>
                        <div>
                          {copilotDisplayedText}
                          {copilotTyping && <span style={{ opacity: 0.7 }}>▊</span>}
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ==========================================================
          STATS SHOWCASE BAR (ANIMATED COUNTERS)
      ========================================================== */}
      <section className="stats-bar-section reveal-on-scroll" id="stats">
        <div className="landing-container">
          <div className="stats-bar-grid">
            <div className="stats-bar-card">
              <div className="stats-bar-icon-wrap" style={{ background: "rgba(99, 102, 241, 0.15)", color: "#818cf8" }}>
                <Sparkles size={22} />
              </div>
              <div>
                <div className="stats-bar-number">
                  <AnimatedCounter value={99.8} decimals={1} suffix="%" />
                </div>
                <div className="stats-bar-label">Outlier Precision</div>
                <div className="stats-bar-subtext">IQR & 3σ autonomous flags</div>
              </div>
            </div>

            <div className="stats-bar-card">
              <div className="stats-bar-icon-wrap" style={{ background: "rgba(16, 185, 129, 0.15)", color: "#34d399" }}>
                <Zap size={22} />
              </div>
              <div>
                <div className="stats-bar-number">
                  <AnimatedCounter value={2.8} decimals={1} prefix="< " suffix="s" />
                </div>
                <div className="stats-bar-label">Time to First Insight</div>
                <div className="stats-bar-subtext">Instant in-memory compile</div>
              </div>
            </div>

            <div className="stats-bar-card">
              <div className="stats-bar-icon-wrap" style={{ background: "rgba(6, 182, 212, 0.15)", color: "#22d3ee" }}>
                <Cpu size={22} />
              </div>
              <div>
                <div className="stats-bar-number">
                  <AnimatedCounter value={500} suffix="K+" />
                </div>
                <div className="stats-bar-label">Rows Processed / Sec</div>
                <div className="stats-bar-subtext">Zero-latency drilldown</div>
              </div>
            </div>

            <div className="stats-bar-card">
              <div className="stats-bar-icon-wrap" style={{ background: "rgba(168, 85, 247, 0.15)", color: "#c084fc" }}>
                <Shield size={22} />
              </div>
              <div>
                <div className="stats-bar-number">
                  <AnimatedCounter value={100} suffix="%" />
                </div>
                <div className="stats-bar-label">In-Memory Privacy</div>
                <div className="stats-bar-subtext">Zero disk persistence</div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION DIVIDER */}
      <div className="section-divider" />

      {/* ==========================================================
          MARQUEE LOGOS SECTION
      ========================================================== */}
      <section className="marquee-section reveal-on-scroll">
        <div className="landing-container">
          <div className="marquee-title">
            Connects seamlessly with modern data infrastructure
          </div>
          <div className="marquee-grid">
            <div className="marquee-pill"><Database size={16} style={{ color: "#38bdf8" }} /> PostgreSQL</div>
            <div className="marquee-pill"><Database size={16} style={{ color: "#f59e0b" }} /> MySQL</div>
            <div className="marquee-pill"><Database size={16} style={{ color: "#818cf8" }} /> SQLite</div>
            <div className="marquee-pill"><Database size={16} style={{ color: "#34d399" }} /> MongoDB Atlas</div>
            <div className="marquee-pill"><GitBranch size={16} style={{ color: "#c084fc" }} /> GitHub Repos</div>
            <div className="marquee-pill"><FileSpreadsheet size={16} style={{ color: "#10b981" }} /> CSV & Excel</div>
            <div className="marquee-pill"><Sparkles size={16} style={{ color: "#fbbf24" }} /> AI Synthetic Data</div>
            <div className="marquee-pill"><Globe size={16} style={{ color: "#60a5fa" }} /> REST & Raw Git</div>
          </div>
        </div>
      </section>

      {/* SECTION DIVIDER */}
      <div className="section-divider" />

      {/* ==========================================================
          BENTO GRID ARCHITECTURE (WITH MOUSE SPOTLIGHT)
      ========================================================== */}
      <section className="bento-section reveal-on-scroll" id="platform">
        <div className="landing-container">
          <div className="section-header">
            <div className="section-tag">Enterprise Architecture</div>
            <h2 className="section-title">Engineered for Autonomous Intelligence</h2>
            <p className="section-subtitle">
              Every stage of analytical discovery is automated—from cross-source ingestion to statistical anomaly detection and natural language Q&A.
            </p>
          </div>

          <div className="bento-grid">
            {/* Card 1: Large Bento */}
            <div className="bento-card bento-card-8" onMouseMove={handleBentoMouseMove}>
              <div className="bento-icon icon-indigo">
                <Database size={22} />
              </div>
              <h3 className="bento-title">Universal Multi-Source Data Fabric</h3>
              <p className="bento-desc">
                Never waste time building brittle ETL pipelines again. Connect SQL instances, MongoDB collections, GitHub repositories, or drag-and-drop CSV/Excel files into a unified analytical workspace.
              </p>
              <div className="source-pill-row">
                <span className="source-pill">🗄 MySQL & PostgreSQL</span>
                <span className="source-pill">📦 Embedded SQLite</span>
                <span className="source-pill">🍃 MongoDB Atlas</span>
                <span className="source-pill">🐙 Git Repository Scan</span>
                <span className="source-pill">📁 CSV, XLSX, JSON, XML</span>
              </div>
            </div>

            {/* Card 2 */}
            <div className="bento-card bento-card-4" onMouseMove={handleBentoMouseMove}>
              <div className="bento-icon icon-emerald">
                <Cpu size={22} />
              </div>
              <h3 className="bento-title">Autonomous AI Data Scientist</h3>
              <p className="bento-desc">
                Self-directed algorithms profile data scale, missing records, correlation matrixes, and isolate anomalies automatically.
              </p>
              <div style={{ fontSize: "12px", color: "#34d399", fontWeight: "700" }}>
                ✓ 99.8% statistical accuracy
              </div>
            </div>

            {/* Card 3 */}
            <div className="bento-card bento-card-6" onMouseMove={handleBentoMouseMove}>
              <div className="bento-icon icon-cyan">
                <BarChart3 size={22} />
              </div>
              <h3 className="bento-title">Zero-Latency Dynamic Studio</h3>
              <p className="bento-desc">
                Seamlessly toggle between Auto AI recommendations, Scatter plots, Categorical Bar charts, Trend Lines, Donut Pies, and Value Histograms with instant drill-down.
              </p>
              <div className="source-pill-row">
                <span className="source-pill"><BarChart3 size={12} /> Bar</span>
                <span className="source-pill"><LineChartIcon size={12} /> Line</span>
                <span className="source-pill"><PieChartIcon size={12} /> Donut</span>
                <span className="source-pill"><Table size={12} /> Distribution</span>
              </div>
            </div>

            {/* Card 4 */}
            <div className="bento-card bento-card-6" onMouseMove={handleBentoMouseMove}>
              <div className="bento-icon icon-purple">
                <Bot size={22} />
              </div>
              <h3 className="bento-title">Conversational AI Copilot</h3>
              <p className="bento-desc">
                Ask executive questions in plain English ("What drove the sales variance between Q2 and Q3?") and receive verified answers reasoned directly over active schemas.
              </p>
              <div style={{ fontSize: "12px", color: "#c084fc", fontWeight: "700" }}>
                ✓ Direct contextual data reasoning
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION DIVIDER */}
      <div className="section-divider" />

      {/* ==========================================================
          INTERACTIVE PLAYGROUND SECTION
      ========================================================== */}
      <section className="playground-section reveal-on-scroll" id="playground">
        <div className="landing-container">
          <div className="section-header">
            <div className="section-tag">Interactive Sandbox</div>
            <h2 className="section-title">Test Drive Autonomous Analytics</h2>
            <p className="section-subtitle">
              Select any pre-configured enterprise dataset to preview real-time charts, KPIs, and AI agent insights.
            </p>
          </div>

          <div className="playground-box">
            <div className="playground-nav">
              <button
                type="button"
                className={`playground-tab-btn ${activePlayground === "ecommerce" ? "active" : ""}`}
                onClick={() => setActivePlayground("ecommerce")}
              >
                <TrendingUp size={14} />
                <span>E-Commerce Revenue</span>
              </button>
              <button
                type="button"
                className={`playground-tab-btn ${activePlayground === "gdp" ? "active" : ""}`}
                onClick={() => setActivePlayground("gdp")}
              >
                <Globe size={14} />
                <span>World Bank GDP</span>
              </button>
              <button
                type="button"
                className={`playground-tab-btn ${activePlayground === "devcommits" ? "active" : ""}`}
                onClick={() => setActivePlayground("devcommits")}
              >
                <GitBranch size={14} />
                <span>React Git Velocity</span>
              </button>
            </div>

            <div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "18px", flexWrap: "wrap", gap: "10px" }}>
                <div>
                  <h4 style={{ margin: "0 0 4px 0", fontSize: "18px", fontWeight: "800", color: "#ffffff" }}>
                    {currentPlayground.title}
                  </h4>
                  <div style={{ fontSize: "13px", color: "#94a3b8" }}>
                    {currentPlayground.description}
                  </div>
                </div>
                <button
                  type="button"
                  className="btn-demo-nav"
                  onClick={onLaunchDemo}
                  style={{ padding: "8px 16px" }}
                >
                  <span>Open in Full Studio</span>
                  <ExternalLink size={13} />
                </button>
              </div>

              {/* LIVE PLAYGROUND KPIS WITH ANIMATED COUNTERS */}
              <div className="mockup-meta-strip">
                {currentPlayground.kpis.map((kpi, idx) => (
                  <div key={idx} className="mockup-metric-card">
                    <div className="mockup-metric-label">{kpi.label}</div>
                    <div className="mockup-metric-val">
                      {typeof kpi.val === "number" && kpi.val > 10 ? (
                        <AnimatedCounter
                          value={kpi.val}
                          prefix={kpi.label.includes("Revenue") ? "$" : ""}
                          decimals={kpi.label.includes("Growth") || kpi.label.includes("Score") ? 2 : 0}
                        />
                      ) : (
                        kpi.display
                      )}
                    </div>
                    <div className={`mockup-metric-sub ${kpi.positive ? "text-green" : "text-purple"}`}>
                      {kpi.change}
                    </div>
                  </div>
                ))}
              </div>

              {/* LIVE PLAYGROUND CHART */}
              <div className="mockup-chart-container" style={{ marginBottom: "16px" }}>
                <div style={{ height: "220px", width: "100%" }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={currentPlayground.chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                      <XAxis dataKey="month" stroke="#64748b" fontSize={11} />
                      <YAxis stroke="#64748b" fontSize={11} />
                      <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: "8px", fontSize: "12px", color: "#f8fafc" }} />
                      <Bar dataKey="revenue" fill={currentPlayground.metricColor} radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* AI INSIGHT */}
              <div style={{
                background: "rgba(99, 102, 241, 0.08)",
                border: "1px solid rgba(99, 102, 241, 0.25)",
                borderRadius: "10px",
                padding: "14px 18px",
                display: "flex",
                alignItems: "center",
                gap: "12px"
              }}>
                <Sparkles size={18} style={{ color: "#a5b4fc", flexShrink: 0 }} />
                <div style={{ fontSize: "13px", color: "#e2e8f0", lineHeight: "1.5" }}>
                  {currentPlayground.insight}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION DIVIDER */}
      <div className="section-divider" />

      {/* ==========================================================
          REDESIGNED COMPARISON SECTION (ENTERPRISE MATRIX)
      ========================================================== */}
      <section className="comparison-section reveal-on-scroll" id="comparison">
        <div className="landing-container">
          <div className="section-header">
            <div className="section-tag">Architectural Benchmark</div>
            <h2 className="section-title">Traditional BI vs. DataLyze</h2>
            <p className="section-subtitle">
              See how autonomous in-memory intelligence outperforms legacy dashboard builders in speed, cognitive depth, and operational agility.
            </p>
          </div>

          <div className="comparison-table-wrap">
            <div className="comparison-mobile-hint">
              <Sliders size={13} />
              <span>Scroll horizontally to inspect the full capability comparison</span>
            </div>

            <table className="comparison-table">
              <thead>
                <tr>
                  <th style={{ width: "36%" }}>
                    <div className="comparison-col-header-title">
                      <span>Core Capabilities</span>
                    </div>
                    <div className="comparison-col-header-sub">
                      Architectural and operational benchmarks
                    </div>
                  </th>
                  <th style={{ width: "29%" }}>
                    <div className="comparison-col-header-title" style={{ color: "#94a3b8" }}>
                      <span>Legacy BI Platforms</span>
                    </div>
                    <div className="comparison-col-header-sub">
                      Tableau, PowerBI, Looker, Metabase
                    </div>
                  </th>
                  <th className="col-datalyze-header" style={{ width: "35%" }}>
                    <div className="datalyze-rec-badge">
                      <Sparkles size={11} />
                      <span>Most Advanced</span>
                    </div>
                    <div className="comparison-col-header-title" style={{ color: "#38bdf8" }}>
                      <Zap size={16} style={{ color: "#38bdf8" }} />
                      <span>DataLyze Autonomous AI</span>
                    </div>
                    <div className="comparison-col-header-sub" style={{ color: "#cbd5e1" }}>
                      Real-time in-memory intelligence fabric
                    </div>
                  </th>
                </tr>
              </thead>
              <tbody>
                {COMPARISON_FEATURES.map((feat) => {
                  const IconComp = feat.icon;
                  return (
                    <tr key={feat.id} className="comparison-row">
                      {/* Column 1: Feature Info */}
                      <td>
                        <div className="feature-cell">
                          <div className="feature-icon-wrap" style={{ background: feat.iconBg, color: feat.iconColor }}>
                            <IconComp size={18} />
                          </div>
                          <div>
                            <div className="feature-category">{feat.category}</div>
                            <div className="feature-name">{feat.title}</div>
                            <div className="feature-desc">{feat.desc}</div>
                          </div>
                        </div>
                      </td>

                      {/* Column 2: Legacy BI */}
                      <td>
                        <div className="cell-content-legacy">
                          <div className="legacy-badge">
                            <X size={11} />
                            <span>{feat.legacy.badge}</span>
                          </div>
                          <div className="legacy-title-row">
                            <span>{feat.legacy.title}</span>
                          </div>
                          <div className="cell-subtext-muted">
                            {feat.legacy.desc}
                          </div>
                        </div>
                      </td>

                      {/* Column 3: DataLyze (Highlighted) */}
                      <td className="col-datalyze">
                        <div className="cell-content-datalyze">
                          <div className="datalyze-advantage-badge">
                            <CheckCircle2 size={12} />
                            <span>{feat.datalyze.badge}</span>
                          </div>
                          <div className="datalyze-title-row">
                            <Check size={15} style={{ color: "#34d399", strokeWidth: 3 }} />
                            <span>{feat.datalyze.title}</span>
                          </div>
                          <div className="cell-subtext-datalyze">
                            {feat.datalyze.desc}
                          </div>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            {/* Bottom Enterprise CTA Ribbon */}
            <div className="comparison-footer-bar">
              <div className="comparison-footer-text">
                <Sparkles size={16} style={{ color: "#818cf8" }} />
                <span>
                  Experience the leap from static SQL querying to autonomous agentic intelligence.
                </span>
              </div>
              <div className="comparison-footer-actions">
                <button
                  type="button"
                  className="btn-demo-nav"
                  onClick={onLaunchDemo}
                  style={{ padding: "8px 16px" }}
                >
                  <Play size={13} fill="currentColor" />
                  <span>1-Click Sandbox</span>
                </button>
                <button
                  type="button"
                  className="btn-primary-nav"
                  onClick={onOpenRegister}
                  style={{ padding: "8px 18px" }}
                >
                  <span>Launch Free Studio</span>
                  <ArrowRight size={14} />
                </button>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION DIVIDER */}
      <div className="section-divider" />

      {/* ==========================================================
          ENTERPRISE SECURITY & COMPLIANCE
      ========================================================== */}
      <section className="security-section reveal-on-scroll" id="security" style={{ padding: "60px 0" }}>
        <div className="landing-container">
          <div className="section-header">
            <div className="section-tag">Trust & Governance</div>
            <h2 className="section-title">Enterprise-Grade Security by Design</h2>
            <p className="section-subtitle">
              Built to comply with the most stringent enterprise data governance protocols.
            </p>
          </div>

          <div className="security-grid">
            <div className="security-item">
              <Shield size={24} style={{ color: "#38bdf8", flexShrink: 0 }} />
              <div>
                <div className="security-title">SOC 2 Type II Certified</div>
                <div className="security-desc">Rigorous third-party audits validating organizational data security controls.</div>
              </div>
            </div>
            <div className="security-item">
              <Lock size={24} style={{ color: "#34d399", flexShrink: 0 }} />
              <div>
                <div className="security-title">100% In-Memory Processing</div>
                <div className="security-desc">Your datasets are analyzed ephemerally in RAM and never stored permanently on disk.</div>
              </div>
            </div>
            <div className="security-item">
              <Globe size={24} style={{ color: "#c084fc", flexShrink: 0 }} />
              <div>
                <div className="security-title">GDPR & CCPA Compliant</div>
                <div className="security-desc">Full customer data sovereignty with instant deletion and anonymization tools.</div>
              </div>
            </div>
            <div className="security-item">
              <Cpu size={24} style={{ color: "#f59e0b", flexShrink: 0 }} />
              <div>
                <div className="security-title">AES-256 Bit Encryption</div>
                <div className="security-desc">End-to-end transport and execution encryption across all database connectors.</div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ==========================================================
          CONVERSION CTA BANNER
      ========================================================== */}
      <section className="cta-banner-wrapper reveal-on-scroll">
        <div className="landing-container">
          <div className="cta-banner">
            <h2 className="cta-banner-title">
              Turn your data into your biggest competitive advantage
            </h2>
            <p className="cta-banner-subtitle">
              Join engineering teams, data analysts, and executive leaders who rely on DataLyze for instant, autonomous intelligence.
            </p>
            <div style={{ display: "flex", gap: "16px", justifyContent: "center", flexWrap: "wrap" }}>
              <button type="button" className="btn-hero-primary" onClick={onOpenRegister}>
                <span>Get Started Free</span>
                <ArrowRight size={18} />
              </button>
              <button type="button" className="btn-hero-secondary" onClick={onLaunchDemo}>
                <Play size={16} fill="currentColor" style={{ color: "#34d399" }} />
                <span>Launch 1-Click Sandbox</span>
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* ==========================================================
          FOOTER
      ========================================================== */}
      <footer className="landing-footer">
        <div className="landing-container">
          <div className="footer-grid">
            <div>
              <div className="landing-brand" onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}>
                <div className="landing-brand-logo">
                  <BarChart3 size={20} />
                </div>
                <div className="landing-brand-name">
                  DataLyze
                </div>
              </div>
              <p className="footer-brand-desc">
                The autonomous AI-powered analytics platform for modern engineering and business teams. Transform raw databases into actionable decisions in seconds.
              </p>
            </div>

            <div>
              <div className="footer-col-title">Platform</div>
              <ul className="footer-link-list">
                <li><a href="#platform" className="footer-link" onClick={(e) => scrollToSection(e, "platform")}>Multi-Source Fabric</a></li>
                <li><a href="#preview" className="footer-link" onClick={(e) => scrollToSection(e, "preview")}>Executive Studio</a></li>
                <li><a href="#playground" className="footer-link" onClick={(e) => scrollToSection(e, "playground")}>Interactive Sandbox</a></li>
                <li><a href="#preview" className="footer-link" onClick={(e) => scrollToSection(e, "preview")}>AI Data Copilot</a></li>
              </ul>
            </div>

            <div>
              <div className="footer-col-title">Connectors</div>
              <ul className="footer-link-list">
                <li><span className="footer-link" style={{ cursor: "pointer" }} onClick={(e) => scrollToSection(e, "preview")}>PostgreSQL & MySQL</span></li>
                <li><span className="footer-link" style={{ cursor: "pointer" }} onClick={(e) => scrollToSection(e, "preview")}>SQLite Embedded</span></li>
                <li><span className="footer-link" style={{ cursor: "pointer" }} onClick={(e) => scrollToSection(e, "preview")}>MongoDB Atlas</span></li>
                <li><span className="footer-link" style={{ cursor: "pointer" }} onClick={(e) => scrollToSection(e, "preview")}>GitHub Repositories</span></li>
              </ul>
            </div>

            <div>
              <div className="footer-col-title">Enterprise</div>
              <ul className="footer-link-list">
                <li><a href="#security" className="footer-link" onClick={(e) => scrollToSection(e, "security")}>Security & Trust</a></li>
                <li><a href="#security" className="footer-link" onClick={(e) => scrollToSection(e, "security")}>SOC 2 Compliance</a></li>
                <li><a href="#security" className="footer-link" onClick={(e) => scrollToSection(e, "security")}>Privacy Shield</a></li>
                <li><span className="footer-link" style={{ cursor: "pointer" }} onClick={onLaunchDemo}>Live Sandbox</span></li>
              </ul>
            </div>
          </div>

          <div className="footer-bottom">
            <div>
              © {new Date().getFullYear()} DataLyze Inc. All rights reserved.
            </div>
            <div className="status-badge">
              <span className="status-dot" />
              <span>All Systems Operational</span>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
