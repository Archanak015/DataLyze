/**
 * DataLyze Dynamic Visualization Engine
 * Automatic Data Type Detection, Axis Schema Validation, Dynamic Selection, and Centralized Rendering.
 */

// 1. DATA TYPE DETECTION
export const DATA_TYPES = {
  NUMERIC: "numeric",
  CATEGORICAL: "categorical",
  DATE: "date",
  BOOLEAN: "boolean",
};

/**
 * Detects the data type of a given column from dataset rows.
 * Handles mixed values, missing values, numbers formatted as strings, booleans, dates.
 */
export function detectColumnType(data = [], colName = "") {
  if (!colName || !Array.isArray(data) || data.length === 0) {
    return DATA_TYPES.CATEGORICAL;
  }

  let nonNullCount = 0;
  let numericCount = 0;
  let boolCount = 0;
  let dateCount = 0;

  // Check up to 500 samples for high performance & accuracy
  const sampleLimit = Math.min(data.length, 500);

  // Common date regex patterns: YYYY-MM-DD, MM/DD/YYYY, DD-MM-YYYY, ISO strings
  const datePattern = /^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?:[T\s]\d{1,2}:\d{1,2}(?::\d{1,2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?$/;
  const slashDatePattern = /^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}$/;

  for (let i = 0; i < sampleLimit; i++) {
    const val = data[i]?.[colName];
    if (val === null || val === undefined || val === "") continue;

    nonNullCount++;

    // Boolean check
    if (
      typeof val === "boolean" ||
      val === "true" ||
      val === "false" ||
      val === "TRUE" ||
      val === "FALSE"
    ) {
      boolCount++;
      continue;
    }

    // Pure number check (excluding booleans)
    if (typeof val === "number" && !isNaN(val)) {
      numericCount++;
      continue;
    }

    if (typeof val === "string") {
      const trimmed = val.trim();
      // Test if string can be cleanly converted to a finite number
      const num = Number(trimmed);
      if (!isNaN(num) && trimmed !== "" && !trimmed.includes("-") && !trimmed.includes("/")) {
        numericCount++;
        continue;
      }

      // Date check
      if (datePattern.test(trimmed) || slashDatePattern.test(trimmed)) {
        const parsed = Date.parse(trimmed);
        if (!isNaN(parsed)) {
          dateCount++;
          continue;
        }
      }
    }
  }

  if (nonNullCount === 0) {
    return DATA_TYPES.CATEGORICAL;
  }

  // Determine dominant type (>= 75% threshold)
  if (numericCount / nonNullCount >= 0.75) {
    return DATA_TYPES.NUMERIC;
  }
  if (boolCount / nonNullCount >= 0.75) {
    return DATA_TYPES.BOOLEAN;
  }
  if (dateCount / nonNullCount >= 0.75) {
    return DATA_TYPES.DATE;
  }

  return DATA_TYPES.CATEGORICAL;
}

/**
 * Inspects all columns in a dataset and returns a dictionary of column -> data type,
 * along with partitioned arrays of numeric, categorical, date, and boolean columns.
 */
export function analyzeDatasetSchema(data = [], existingProfile = {}) {
  const schema = {
    allColumns: [],
    columnTypes: {},
    numericColumns: [],
    categoricalColumns: [],
    dateColumns: [],
    booleanColumns: [],
  };

  if (!Array.isArray(data) || data.length === 0) {
    // Fall back to existing profile if available
    const existingNum = existingProfile.numeric_columns || existingProfile.numericColumns || [];
    const existingCat = existingProfile.categorical_columns || existingProfile.categoricalColumns || [];
    schema.numericColumns = [...existingNum];
    schema.categoricalColumns = [...existingCat];
    schema.allColumns = [...existingNum, ...existingCat];
    existingNum.forEach((c) => (schema.columnTypes[c] = DATA_TYPES.NUMERIC));
    existingCat.forEach((c) => (schema.columnTypes[c] = DATA_TYPES.CATEGORICAL));
    return schema;
  }

  // Extract all distinct column keys across sample
  const keySet = new Set();
  const sampleLimit = Math.min(data.length, 50);
  for (let i = 0; i < sampleLimit; i++) {
    const row = data[i];
    if (row && typeof row === "object") {
      Object.keys(row).forEach((k) => keySet.add(k));
    }
  }

  schema.allColumns = Array.from(keySet);

  schema.allColumns.forEach((col) => {
    const type = detectColumnType(data, col);
    schema.columnTypes[col] = type;
    if (type === DATA_TYPES.NUMERIC) {
      schema.numericColumns.push(col);
    } else if (type === DATA_TYPES.DATE) {
      schema.dateColumns.push(col);
    } else if (type === DATA_TYPES.BOOLEAN) {
      schema.booleanColumns.push(col);
    } else {
      schema.categoricalColumns.push(col);
    }
  });

  // Ensure known backend profile classifications are respected if dataset sample is small
  const knownNum = existingProfile.numeric_columns || existingProfile.numericColumns || [];
  knownNum.forEach((col) => {
    if (schema.allColumns.includes(col) && !schema.numericColumns.includes(col)) {
      schema.numericColumns.push(col);
      schema.columnTypes[col] = DATA_TYPES.NUMERIC;
      schema.categoricalColumns = schema.categoricalColumns.filter((c) => c !== col);
    }
  });

  return schema;
}

// 2. CHART RULES & RESTRICTIONS
export const CHART_TYPES = {
  SCATTER: "scatter",
  BAR: "bar",
  LINE: "line",
  HISTOGRAM: "histogram",
  PIE: "pie",
};

/**
 * Returns allowed column options and validation rules for a given chart type and axis.
 */
export function getChartColumnRestrictions(chartType, schema) {
  const normType = (chartType || "scatter").toLowerCase();
  const { numericColumns = [], categoricalColumns = [], dateColumns = [], booleanColumns = [], allColumns = [] } = schema;

  switch (normType) {
    case CHART_TYPES.SCATTER:
      return {
        chartType: CHART_TYPES.SCATTER,
        allowedXTypes: [DATA_TYPES.NUMERIC],
        allowedYTypes: [DATA_TYPES.NUMERIC],
        validXColumns: numericColumns,
        validYColumns: numericColumns,
        hasYAxis: true,
        isYFixed: false,
        isPieFormat: false,
        description: "Scatter Chart requires Numeric X-axis and Numeric Y-axis.",
      };

    case CHART_TYPES.BAR:
      // X-axis: Categorical or Numeric (or Date or Boolean)
      // Y-axis: Numeric only (aggregated)
      const validBarX = [...categoricalColumns, ...numericColumns, ...dateColumns, ...booleanColumns];
      return {
        chartType: CHART_TYPES.BAR,
        allowedXTypes: [DATA_TYPES.CATEGORICAL, DATA_TYPES.NUMERIC, DATA_TYPES.DATE, DATA_TYPES.BOOLEAN],
        allowedYTypes: [DATA_TYPES.NUMERIC],
        validXColumns: validBarX.length > 0 ? validBarX : allColumns,
        validYColumns: numericColumns,
        hasYAxis: true,
        isYFixed: false,
        isPieFormat: false,
        description: "Bar Chart requires Categorical or Numeric X-axis and Numeric Y-axis.",
      };

    case CHART_TYPES.LINE:
      // X-axis: Numeric, Date, or Ordered Category
      // Y-axis: Numeric only
      const validLineX = [...dateColumns, ...numericColumns, ...categoricalColumns];
      return {
        chartType: CHART_TYPES.LINE,
        allowedXTypes: [DATA_TYPES.DATE, DATA_TYPES.NUMERIC, DATA_TYPES.CATEGORICAL],
        allowedYTypes: [DATA_TYPES.NUMERIC],
        validXColumns: validLineX.length > 0 ? validLineX : allColumns,
        validYColumns: numericColumns,
        hasYAxis: true,
        isYFixed: false,
        isPieFormat: false,
        description: "Line Chart requires Numeric, Date, or Categorical X-axis and Numeric Y-axis.",
      };

    case CHART_TYPES.HISTOGRAM:
      // X-axis: Numeric only
      // Y-axis: Automatically Frequency (Do not allow manual Y-axis selection)
      return {
        chartType: CHART_TYPES.HISTOGRAM,
        allowedXTypes: [DATA_TYPES.NUMERIC],
        allowedYTypes: [],
        validXColumns: numericColumns,
        validYColumns: [],
        hasYAxis: false, // Handled automatically as Frequency
        isYFixed: true,
        fixedYLabel: "Frequency",
        isPieFormat: false,
        description: "Histogram requires Numeric column for distribution binning. Y-axis is always Frequency.",
      };

    case CHART_TYPES.PIE:
      // Category: Categorical column (or Date / Boolean)
      // Value: Numeric column
      const validCategories = [...categoricalColumns, ...dateColumns, ...booleanColumns];
      return {
        chartType: CHART_TYPES.PIE,
        allowedCategoryTypes: [DATA_TYPES.CATEGORICAL, DATA_TYPES.DATE, DATA_TYPES.BOOLEAN],
        allowedValueTypes: [DATA_TYPES.NUMERIC],
        validCategoryColumns: validCategories.length > 0 ? validCategories : (allColumns.length > 0 ? [allColumns[0]] : []),
        validValueColumns: numericColumns,
        hasYAxis: false,
        isYFixed: false,
        isPieFormat: true,
        description: "Pie Chart requires Categorical column for slices and Numeric column (or record count) for values.",
      };

    default:
      return {
        chartType: normType,
        validXColumns: allColumns,
        validYColumns: numericColumns,
        hasYAxis: true,
        isYFixed: false,
        isPieFormat: false,
        description: "",
      };
  }
}

/**
 * Validates current X and Y selections. If invalid, automatically picks the first valid column.
 */
export function resolveValidChartSelections({
  chartType,
  currentX,
  currentY,
  currentCategory,
  currentValue,
  schema,
  aiDefaults = {},
}) {
  const normType = (chartType || "scatter").toLowerCase();
  const restrictions = getChartColumnRestrictions(normType, schema);

  const {
    validXColumns = [],
    validYColumns = [],
    validCategoryColumns = [],
    validValueColumns = [],
  } = restrictions;

  // Check if compatible columns exist
  let isCompatible = true;
  let compatibilityError = null;

  if (normType === CHART_TYPES.SCATTER) {
    if (validXColumns.length < 1 || validYColumns.length < 1) {
      isCompatible = false;
      compatibilityError = "Scatter Chart requires at least one numeric column for both axes. No compatible numeric columns are available in this dataset.";
    }
  } else if (normType === CHART_TYPES.BAR) {
    if (validYColumns.length < 1) {
      isCompatible = false;
      compatibilityError = "Bar Chart requires at least one numeric column for aggregation on the Y-axis. No compatible numeric columns are available.";
    }
  } else if (normType === CHART_TYPES.LINE) {
    if (validYColumns.length < 1) {
      isCompatible = false;
      compatibilityError = "Line Chart requires at least one numeric column on the Y-axis. No compatible numeric columns are available.";
    }
  } else if (normType === CHART_TYPES.HISTOGRAM) {
    if (validXColumns.length < 1) {
      isCompatible = false;
      compatibilityError = "Histogram requires at least one numeric column for frequency distribution. No compatible numeric columns are available.";
    }
  } else if (normType === CHART_TYPES.PIE) {
    if (validCategoryColumns.length < 1) {
      isCompatible = false;
      compatibilityError = "Pie Chart requires a categorical column for category slices. No compatible columns are available.";
    }
  }

  // Resolve X-Axis / Category
  let resolvedX = currentX;
  if (!resolvedX || !validXColumns.includes(resolvedX)) {
    // Try AI default if valid
    if (aiDefaults.x && validXColumns.includes(aiDefaults.x)) {
      resolvedX = aiDefaults.x;
    } else {
      resolvedX = validXColumns[0] || "";
    }
  }

  // Resolve Y-Axis
  let resolvedY = currentY;
  if (normType === CHART_TYPES.HISTOGRAM) {
    resolvedY = "Frequency";
  } else if (restrictions.hasYAxis) {
    if (!resolvedY || !validYColumns.includes(resolvedY)) {
      // If Scatter and X is chosen, try second numeric column for Y if available
      if (normType === CHART_TYPES.SCATTER && validYColumns.length > 1 && validYColumns[0] === resolvedX) {
        resolvedY = validYColumns[1];
      } else if (aiDefaults.y && validYColumns.includes(aiDefaults.y)) {
        resolvedY = aiDefaults.y;
      } else {
        resolvedY = validYColumns[0] || "";
      }
    }
  }

  // Resolve Pie Category and Value
  let resolvedCategory = currentCategory || resolvedX;
  if (!resolvedCategory || !validCategoryColumns.includes(resolvedCategory)) {
    resolvedCategory = validCategoryColumns[0] || "";
  }

  let resolvedValue = currentValue || resolvedY;
  if (!resolvedValue || !validValueColumns.includes(resolvedValue)) {
    resolvedValue = validValueColumns[0] || "";
  }

  return {
    isCompatible,
    compatibilityError,
    resolvedX,
    resolvedY,
    resolvedCategory,
    resolvedValue,
    restrictions,
  };
}

/**
 * Format column names into human-readable titles.
 */
export function formatColumnTitle(col) {
  if (!col) return "";
  return String(col)
    .replace(/[_-]/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

/**
 * Computes descriptive dynamic axis labels for any chart type and selection.
 */
export function getDescriptiveAxisLabels({
  chartType,
  xColumn,
  yColumn,
  categoryColumn,
  valueColumn,
  aggregation = "average",
}) {
  const normType = (chartType || "scatter").toLowerCase();

  switch (normType) {
    case CHART_TYPES.SCATTER:
      return {
        x: formatColumnTitle(xColumn) || "X-Axis",
        y: formatColumnTitle(yColumn) || "Y-Axis",
      };

    case CHART_TYPES.BAR:
      const aggPrefix =
        aggregation === "sum" ? "Total" :
        aggregation === "count" ? "Count of" :
        aggregation === "min" ? "Min" :
        aggregation === "max" ? "Max" : "Average";
      return {
        x: formatColumnTitle(xColumn) || "Category",
        y: `${aggPrefix} ${formatColumnTitle(yColumn)}`.trim() || "Aggregated Value",
      };

    case CHART_TYPES.HISTOGRAM:
      return {
        x: formatColumnTitle(xColumn) || "Numeric Value",
        y: "Frequency",
      };

    case CHART_TYPES.LINE:
      return {
        x: formatColumnTitle(xColumn) || "Dimension / Time",
        y: formatColumnTitle(yColumn) || "Value",
      };

    case CHART_TYPES.PIE:
      return {
        category: formatColumnTitle(categoryColumn || xColumn) || "Category",
        value: formatColumnTitle(valueColumn || yColumn) || "Value",
      };

    default:
      return {
        x: formatColumnTitle(xColumn) || "X-Axis",
        y: formatColumnTitle(yColumn) || "Y-Axis",
      };
  }
}
