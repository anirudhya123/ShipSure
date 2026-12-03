export interface ApiHealth {
  application: string;
  service: string;
  status: string;
}

export interface MlHealth {
  status: string;
  model_loaded: boolean;
}

export interface DatabaseHealth {
  database: string;
  status: string;
}

export interface PredictionRecord {
  predictionId: string;
  orderReference: string | null;
  modelVersion: string;
  lateDeliveryProbability: number;
  riskThreshold: number;
  riskLevel: string;
  isHighRisk: boolean;
  createdAtUtc: string;
}

export type ReferenceKind = 'customers' | 'products' | 'sellers';

export interface ReferenceOption {
  id: string;
  label: string;
  detail: string;
}

export interface OrderPredictionPayload {
  order: {
    order_id: string;
    customer_id: string;
    order_purchase_timestamp: string;
    order_approved_at: string;
    order_estimated_delivery_date: string;
  };
  items: {
    order_item_id: number;
    product_id: string;
    seller_id: string;
    price: number;
    freight_value: number;
  }[];
}

// Render supplies the API hostname without https://.
// Locally, the empty value preserves the Vite /api proxy.
const configuredApiBaseUrl =
  import.meta.env.VITE_API_BASE_URL?.trim() ?? '';

const API_BASE_URL = configuredApiBaseUrl
  ? `${
      /^https?:\/\//i.test(configuredApiBaseUrl) ? '' : 'https://'
    }${configuredApiBaseUrl.replace(/\/+$/, '')}`
  : '';

async function getErrorMessage(response: Response): Promise<string> {
  const fallback = `Request failed with status ${response.status}`;

  try {
    const body: unknown = await response.json();

    if (typeof body !== 'object' || body === null) {
      return fallback;
    }

    const data = body as Record<string, unknown>;

    if (typeof data.error === 'string') {
      return data.error;
    }

    if (typeof data.detail === 'string') {
      return data.detail;
    }

    if (data.detail !== undefined) {
      return typeof data.detail === 'object'
        ? JSON.stringify(data.detail)
        : String(data.detail);
    }

    if (typeof data.title === 'string') {
      return data.title;
    }
  } catch {
    // Retain the default HTTP error message.
  }

  return fallback;
}

async function request<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: {
      Accept: 'application/json',
      ...options.headers,
    },
  });

  if (!response.ok) {
    throw new Error(await getErrorMessage(response));
  }

  return response.json() as Promise<T>;
}

export const api = {
  getApiHealth: () => request<ApiHealth>('/api/health'),

  getMlHealth: () => request<MlHealth>('/api/health/ml-service'),

  getDatabaseHealth: () =>
    request<DatabaseHealth>('/api/health/database'),

  getPredictions: (limit = 20) =>
    request<PredictionRecord[]>(`/api/predictions?limit=${limit}`),

  getPredictionById: (id: string) =>
    request<PredictionRecord>(`/api/predictions/${id}`),

  predictOrder: (payload: OrderPredictionPayload) =>
    request<PredictionRecord>('/api/predictions/order', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    }),

  searchReferences: (
    kind: ReferenceKind,
    query: string,
    signal?: AbortSignal,
  ) =>
    request<ReferenceOption[]>(
      `/api/reference/${kind}?q=${encodeURIComponent(query)}&limit=10`,
      { signal },
    ),
};