
import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  type FormEvent,
} from 'react';

import './App.css';

import ReferenceSearchInput from './ReferenceSearchInput';

import {
  api,
  type ApiHealth,
  type DatabaseHealth,
  type MlHealth,
  type OrderPredictionPayload,
  type PredictionRecord,
} from './services/api';


type ServiceStatus = 'healthy' | 'unavailable' | 'checking';

type DashboardResults = [
  PromiseSettledResult<ApiHealth>,
  PromiseSettledResult<MlHealth>,
  PromiseSettledResult<DatabaseHealth>,
  PromiseSettledResult<PredictionRecord[]>,
];

type OrderItemDraft = {
  key: number;
  productId: string | null;
  sellerId: string | null;
  price: string;
  freightValue: string;
};


function createEmptyItem(key: number): OrderItemDraft {
  return {
    key,
    productId: null,
    sellerId: null,
    price: '',
    freightValue: '',
  };
}


function formatPercentage(value: number): string {
  return `${(value * 100).toFixed(2)}%`;
}


function formatDate(value: string): string {
  return new Date(value).toLocaleString([], {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}


// ============================================================
// HEALTH CARD
// ============================================================

function HealthCard({
  name,
  description,
  status,
}: {
  name: string;
  description: string;
  status: ServiceStatus;
}) {
  const label =
    status === 'healthy'
      ? 'Operational'
      : status === 'checking'
        ? 'Checking'
        : 'Unavailable';

  return (
    <div className="health-card">
      <div className="health-card-top">
        <span className="health-name">{name}</span>
        <span className={`status-indicator status-${status}`}>
          <span className="status-dot" />
          {label}
        </span>
      </div>
      <p>{description}</p>
    </div>
  );
}


// ============================================================
// ORDER ENTRY FORM
// ============================================================

function OrderEntryForm({
  onPredictionCreated,
}: {
  onPredictionCreated: () => Promise<void>;
}) {
  const [orderReference, setOrderReference] = useState('');
  const [customerId, setCustomerId] = useState<string | null>(null);

  const [purchaseTimestamp, setPurchaseTimestamp] = useState('');
  const [approvalTimestamp, setApprovalTimestamp] = useState('');
  const [estimatedDeliveryDate, setEstimatedDeliveryDate] = useState('');

  const [items, setItems] = useState<OrderItemDraft[]>([
    createEmptyItem(1),
  ]);

  const [nextItemKey, setNextItemKey] = useState(2);

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionRecord | null>(
    null,
  );


  function updateItemField(
    key: number,
    field: 'price' | 'freightValue',
    value: string,
  ) {
    setItems((current) =>
      current.map((item) =>
        item.key === key
          ? { ...item, [field]: value }
          : item,
      ),
    );
  }


  function updateItemReference(
    key: number,
    field: 'productId' | 'sellerId',
    value: string | null,
  ) {
    setItems((current) =>
      current.map((item) =>
        item.key === key
          ? { ...item, [field]: value }
          : item,
      ),
    );
  }


  function addItem() {
    if (items.length >= 21) {
      setFormError('A maximum of 21 order items is supported.');
      return;
    }

    setItems((current) => [
      ...current,
      createEmptyItem(nextItemKey),
    ]);

    setNextItemKey((current) => current + 1);
    setFormError(null);
  }


  function removeItem(key: number) {
    setItems((current) =>
      current.length > 1
        ? current.filter((item) => item.key !== key)
        : current,
    );
  }


  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    setFormError(null);
    setPrediction(null);

    if (!orderReference.trim()) {
      setFormError('Enter an order reference.');
      return;
    }

    if (!customerId) {
      setFormError('Search for and select a valid customer.');
      return;
    }

    if (
      !purchaseTimestamp ||
      !approvalTimestamp ||
      !estimatedDeliveryDate
    ) {
      setFormError('Complete all order date and time fields.');
      return;
    }

    if (
      new Date(purchaseTimestamp).getTime() >
      new Date(approvalTimestamp).getTime()
    ) {
      setFormError(
        'Approval timestamp cannot be earlier than purchase timestamp.',
      );
      return;
    }

    if (
      estimatedDeliveryDate <
      approvalTimestamp.slice(0, 10)
    ) {
      setFormError(
        'Estimated delivery date cannot precede the approval date.',
      );
      return;
    }

    const invalidItem = items.find(
      (item) =>
        !item.productId ||
        !item.sellerId ||
        item.price.trim() === '' ||
        item.freightValue.trim() === '' ||
        !Number.isFinite(Number(item.price)) ||
        !Number.isFinite(Number(item.freightValue)) ||
        Number(item.price) < 0 ||
        Number(item.freightValue) < 0,
    );

    if (invalidItem) {
      setFormError(
        'Search for and select a valid product and seller for every item, and enter valid non-negative prices.',
      );
      return;
    }

    const payload: OrderPredictionPayload = {
      order: {
        order_id: orderReference.trim(),
        customer_id: customerId,
        order_purchase_timestamp: purchaseTimestamp,
        order_approved_at: approvalTimestamp,
        order_estimated_delivery_date: estimatedDeliveryDate,
      },

      items: items.map((item, index) => ({
        order_item_id: index + 1,
        product_id: item.productId!,
        seller_id: item.sellerId!,
        price: Number(item.price),
        freight_value: Number(item.freightValue),
      })),
    };

    setIsSubmitting(true);

    try {
      const result = await api.predictOrder(payload);

      setPrediction(result);

      await onPredictionCreated();
    } catch (requestError) {
      setFormError(
        requestError instanceof Error
          ? requestError.message
          : 'Unable to generate the delivery risk prediction.',
      );
    } finally {
      setIsSubmitting(false);
    }
  }


  return (
    <section className="section-block order-entry-section">
      <div className="section-heading">
        <div>
          <h2>New delivery risk prediction</h2>
          <p>
            Search for reference records and enter order details
            to assess delivery risk.
          </p>
        </div>

        <span className="form-tag">ORDER-LEVEL INFERENCE</span>
      </div>

      <form className="order-form" onSubmit={handleSubmit}>
        <div className="form-subsection">
          <div className="form-subsection-heading">
            <div>
              <h3>Order information</h3>
              <p>Prediction is generated after order approval</p>
            </div>
          </div>

          <div className="form-grid">
            <label className="form-field">
              <span>Order reference</span>
              <input
                type="text"
                value={orderReference}
                onChange={(event) =>
                  setOrderReference(event.target.value)
                }
                placeholder="Enter a unique order reference"
                maxLength={100}
                required
              />
            </label>

            <ReferenceSearchInput
              kind="customers"
              label="Customer"
              placeholder="Search customer ID, city, state or postal prefix"
              onSelect={setCustomerId}
            />

            <label className="form-field">
              <span>Purchase date and time</span>
              <input
                type="datetime-local"
                value={purchaseTimestamp}
                onChange={(event) =>
                  setPurchaseTimestamp(event.target.value)
                }
                required
              />
            </label>

            <label className="form-field">
              <span>Approval date and time</span>
              <input
                type="datetime-local"
                value={approvalTimestamp}
                onChange={(event) =>
                  setApprovalTimestamp(event.target.value)
                }
                required
              />
            </label>

            <label className="form-field">
              <span>Estimated delivery date</span>
              <input
                type="date"
                value={estimatedDeliveryDate}
                onChange={(event) =>
                  setEstimatedDeliveryDate(event.target.value)
                }
                required
              />
            </label>
          </div>
        </div>


        <div className="form-subsection">
          <div className="form-subsection-heading items-heading">
            <div>
              <h3>Order items</h3>
              <p>
                Search the product catalogue and select the
                corresponding seller for each item.
              </p>
            </div>

            <button
              type="button"
              className="secondary-button"
              onClick={addItem}
              disabled={items.length >= 21}
            >
              + Add item
            </button>
          </div>


          <div className="item-list">
            {items.map((item, index) => (
              <div className="item-card" key={item.key}>
                <div className="item-card-heading">
                  <strong>Item {index + 1}</strong>

                  {items.length > 1 && (
                    <button
                      type="button"
                      className="remove-item-button"
                      onClick={() => removeItem(item.key)}
                    >
                      Remove
                    </button>
                  )}
                </div>


                <div className="item-fields-grid">
                  <ReferenceSearchInput
                    kind="products"
                    label="Product"
                    placeholder="Search product ID or category"
                    onSelect={(id) =>
                      updateItemReference(
                        item.key,
                        'productId',
                        id,
                      )
                    }
                  />

                  <ReferenceSearchInput
                    kind="sellers"
                    label="Seller"
                    placeholder="Search seller ID, city or state"
                    onSelect={(id) =>
                      updateItemReference(
                        item.key,
                        'sellerId',
                        id,
                      )
                    }
                  />

                  <label className="form-field">
                    <span>Price</span>
                    <input
                      type="number"
                      min="0"
                      step="0.01"
                      value={item.price}
                      onChange={(event) =>
                        updateItemField(
                          item.key,
                          'price',
                          event.target.value,
                        )
                      }
                      placeholder="0.00"
                      required
                    />
                  </label>

                  <label className="form-field">
                    <span>Freight value</span>
                    <input
                      type="number"
                      min="0"
                      step="0.01"
                      value={item.freightValue}
                      onChange={(event) =>
                        updateItemField(
                          item.key,
                          'freightValue',
                          event.target.value,
                        )
                      }
                      placeholder="0.00"
                      required
                    />
                  </label>
                </div>
              </div>
            ))}
          </div>


          <div className="form-footnote">
            Search results come from the current Olist reference dataset.
            Prices and freight values use the dataset's original currency (BRL).
          </div>
        </div>


        {formError && (
          <div className="error-message form-error" role="alert">
            <strong>Prediction could not be generated</strong>
            <span>{formError}</span>
          </div>
        )}


        <div className="form-actions">
          <span className="form-item-count">
            {items.length} {items.length === 1 ? 'item' : 'items'} in this order
          </span>

          <button
            type="submit"
            className="primary-button"
            disabled={isSubmitting}
          >
            {isSubmitting
              ? 'Generating prediction...'
              : 'Predict delivery risk'}
          </button>
        </div>
      </form>


      {prediction && (
        <div className="prediction-result" role="status">
          <div className="prediction-result-top">
            <div>
              <span className="eyebrow">PREDICTION GENERATED</span>
              <h3>Delivery risk assessment</h3>
            </div>

            <span
              className={`risk-badge risk-${prediction.riskLevel.toLowerCase()}`}
            >
              {prediction.riskLevel} RISK
            </span>
          </div>

          <div className="prediction-result-grid">
            <div>
              <span>Late delivery probability</span>
              <strong>
                {formatPercentage(prediction.lateDeliveryProbability)}
              </strong>
            </div>

            <div>
              <span>Risk threshold</span>
              <strong>
                {formatPercentage(prediction.riskThreshold)}
              </strong>
            </div>

            <div>
              <span>Model version</span>
              <strong>{prediction.modelVersion}</strong>
            </div>

            <div>
              <span>Prediction ID</span>
              <strong className="result-id">
                {prediction.predictionId}
              </strong>
            </div>
          </div>

          <p className="result-note">
            Prediction saved successfully. Recent prediction history
            has been refreshed.
          </p>
        </div>
      )}
    </section>
  );
}


// ============================================================
// MAIN DASHBOARD
// ============================================================

function App() {
  const [apiHealth, setApiHealth] = useState<ApiHealth | null>(null);
  const [mlHealth, setMlHealth] = useState<MlHealth | null>(null);
  const [databaseHealth, setDatabaseHealth] =
    useState<DatabaseHealth | null>(null);

  const [records, setRecords] = useState<PredictionRecord[]>([]);

  const [selectedPrediction, setSelectedPrediction] =
    useState<PredictionRecord | null>(null);

  const [isRefreshing, setIsRefreshing] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);

  const [error, setError] = useState<string | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);

  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);


  const loadDashboard = useCallback(async (): Promise<DashboardResults> => {
    return Promise.allSettled([
      api.getApiHealth(),
      api.getMlHealth(),
      api.getDatabaseHealth(),
      api.getPredictions(20),
    ]) as Promise<DashboardResults>;
  }, []);


  const applyDashboardData = useCallback((results: DashboardResults) => {
    const [apiResult, mlResult, databaseResult, predictionsResult] =
      results;

    setApiHealth(
      apiResult.status === 'fulfilled' ? apiResult.value : null,
    );

    setMlHealth(
      mlResult.status === 'fulfilled' ? mlResult.value : null,
    );

    setDatabaseHealth(
      databaseResult.status === 'fulfilled'
        ? databaseResult.value
        : null,
    );

    if (predictionsResult.status === 'fulfilled') {
      setRecords(predictionsResult.value);
      setError(null);
    } else {
      setRecords([]);

      setError(
        predictionsResult.reason instanceof Error
          ? predictionsResult.reason.message
          : 'Unable to retrieve prediction history.',
      );
    }

    setLastUpdated(new Date());
    setIsRefreshing(false);
  }, []);


  useEffect(() => {
    let active = true;

    const load = () => {
      void loadDashboard().then((results) => {
        if (active) {
          applyDashboardData(results);
        }
      });
    };

    load();

    const interval = window.setInterval(load, 30000);

    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, [loadDashboard, applyDashboardData]);


  async function handleRefresh() {
    setIsRefreshing(true);

    const results = await loadDashboard();

    applyDashboardData(results);
  }


  const statistics = useMemo(() => {
    const highRiskCount = records.filter(
      (record) => record.isHighRisk,
    ).length;

    const averageProbability =
      records.length > 0
        ? records.reduce(
            (total, record) =>
              total + record.lateDeliveryProbability,
            0,
          ) / records.length
        : 0;

    return {
      total: records.length,
      highRisk: highRiskCount,
      lowRisk: records.length - highRiskCount,
      averageProbability,
    };
  }, [records]);


  async function openPrediction(id: string) {
    setDetailLoading(true);
    setDetailError(null);
    setSelectedPrediction(null);

    try {
      const prediction = await api.getPredictionById(id);
      setSelectedPrediction(prediction);
    } catch (requestError) {
      setDetailError(
        requestError instanceof Error
          ? requestError.message
          : 'Could not retrieve prediction details.',
      );
    } finally {
      setDetailLoading(false);
    }
  }


  const apiStatus: ServiceStatus =
    apiHealth?.status === 'healthy'
      ? 'healthy'
      : apiHealth === null
        ? 'unavailable'
        : 'checking';

  const mlStatus: ServiceStatus =
    mlHealth?.status === 'healthy' && mlHealth.model_loaded
      ? 'healthy'
      : mlHealth === null
        ? 'unavailable'
        : 'checking';

  const dbStatus: ServiceStatus =
    databaseHealth?.status === 'healthy'
      ? 'healthy'
      : databaseHealth === null
        ? 'unavailable'
        : 'checking';

  const operationalServices = [
    apiStatus,
    mlStatus,
    dbStatus,
  ].filter((status) => status === 'healthy').length;


  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/">
          <span className="brand-icon">S</span>
          <span>
            <strong>ShipSure</strong>
            <small>Logistics Intelligence</small>
          </span>
        </a>

        <div className="topbar-right">
          <span className="environment-label">
            <span className="environment-dot" />
            DEVELOPMENT
          </span>

          <button
            className="refresh-button"
            onClick={() => void handleRefresh()}
            disabled={isRefreshing}
          >
            <span
              className={
                isRefreshing
                  ? 'refresh-icon spinning'
                  : 'refresh-icon'
              }
            >
              ↻
            </span>
            {isRefreshing ? 'Refreshing' : 'Refresh'}
          </button>
        </div>
      </header>


      <main className="dashboard">
        <section className="welcome-section">
          <div>
            <div className="eyebrow">LOGISTICS OVERVIEW</div>
            <h1>Delivery Risk Dashboard</h1>
            <p className="welcome-description">
              Monitor delivery predictions, model performance signals
              and system health from one place.
            </p>
          </div>

          <div className="system-summary">
            <span className="system-summary-icon">✦</span>
            <div>
              <strong>{operationalServices}/3 services online</strong>
              <small>Backend infrastructure status</small>
            </div>
          </div>
        </section>


        <OrderEntryForm onPredictionCreated={handleRefresh} />


        <section className="section-block">
          <div className="section-heading">
            <div>
              <h2>System health</h2>
              <p>Live connectivity status</p>
            </div>

            <span className="updated-label">
              {lastUpdated
                ? `Updated ${lastUpdated.toLocaleTimeString([], {
                    hour: '2-digit',
                    minute: '2-digit',
                  })}`
                : 'Checking services...'}
            </span>
          </div>

          <div className="health-grid">
            <HealthCard
              name="ASP.NET Core API"
              description="Application backend · Port 5001"
              status={apiStatus}
            />

            <HealthCard
              name="Python ML Service"
              description={
                mlHealth?.model_loaded
                  ? 'Model 1.0.0 loaded · Port 8001'
                  : 'Model service connectivity'
              }
              status={mlStatus}
            />

            <HealthCard
              name="Supabase PostgreSQL"
              description="Hosted prediction database"
              status={dbStatus}
            />
          </div>
        </section>


        <section className="section-block">
          <div className="section-heading">
            <div>
              <h2>Prediction overview</h2>
              <p>Based on the most recent records retrieved</p>
            </div>
          </div>

          <div className="stats-grid">
            <article className="stat-card">
              <div className="stat-label">Records loaded</div>
              <div className="stat-value">{statistics.total}</div>
              <div className="stat-caption">Recent prediction history</div>
              <span className="stat-icon icon-blue">▤</span>
            </article>

            <article className="stat-card">
              <div className="stat-label">High-risk predictions</div>
              <div className="stat-value">{statistics.highRisk}</div>
              <div className="stat-caption">Flagged in recent records</div>
              <span className="stat-icon icon-red">!</span>
            </article>

            <article className="stat-card">
              <div className="stat-label">Low-risk predictions</div>
              <div className="stat-value">{statistics.lowRisk}</div>
              <div className="stat-caption">Not flagged as high risk</div>
              <span className="stat-icon icon-green">✓</span>
            </article>

            <article className="stat-card">
              <div className="stat-label">Average risk score</div>
              <div className="stat-value">
                {formatPercentage(statistics.averageProbability)}
              </div>
              <div className="stat-caption">Across loaded records</div>
              <span className="stat-icon icon-purple">％</span>
            </article>
          </div>
        </section>


        <section className="section-block history-section">
          <div className="section-heading">
            <div>
              <h2>Recent predictions</h2>
              <p>Prediction records stored in Supabase</p>
            </div>

            <span className="record-count">
              {records.length} records
            </span>
          </div>

          {error && (
            <div className="error-message">
              <strong>Unable to load prediction history</strong>
              <span>{error}</span>
            </div>
          )}

          <div className="table-container">
            <table>
              <thead>
                <tr>
                  <th>Order reference</th>
                  <th>Probability</th>
                  <th>Risk level</th>
                  <th>Model</th>
                  <th>Created</th>
                  <th />
                </tr>
              </thead>

              <tbody>
                {records.map((record) => (
                  <tr key={record.predictionId}>
                    <td>
                      <span className="order-reference">
                        {record.orderReference ?? 'Unlinked prediction'}
                      </span>

                      <small className="record-id">
                        {record.predictionId.slice(0, 8)}
                      </small>
                    </td>

                    <td>
                      <strong>
                        {formatPercentage(record.lateDeliveryProbability)}
                      </strong>
                    </td>

                    <td>
                      <span
                        className={`risk-badge risk-${record.riskLevel.toLowerCase()}`}
                      >
                        {record.riskLevel}
                      </span>
                    </td>

                    <td>{record.modelVersion}</td>
                    <td>{formatDate(record.createdAtUtc)}</td>

                    <td>
                      <button
                        className="view-button"
                        onClick={() =>
                          void openPrediction(record.predictionId)
                        }
                      >
                        View details →
                      </button>
                    </td>
                  </tr>
                ))}

                {!isRefreshing && records.length === 0 && !error && (
                  <tr>
                    <td colSpan={6} className="empty-state">
                      No prediction records yet.
                    </td>
                  </tr>
                )}

                {isRefreshing && records.length === 0 && (
                  <tr>
                    <td colSpan={6} className="empty-state">
                      Loading prediction history...
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>


          {detailError && (
            <div className="error-message">{detailError}</div>
          )}

          {detailLoading && (
            <p className="detail-loading">
              Loading prediction details...
            </p>
          )}

          {selectedPrediction && (
            <div className="detail-panel">
              <div className="detail-heading">
                <div>
                  <span className="eyebrow">PREDICTION DETAILS</span>
                  <h3>
                    {selectedPrediction.orderReference ?? 'Unlinked order'}
                  </h3>
                </div>

                <button
                  className="close-button"
                  onClick={() => setSelectedPrediction(null)}
                  aria-label="Close prediction details"
                >
                  ×
                </button>
              </div>

              <div className="detail-grid">
                <div>
                  <span>Prediction ID</span>
                  <strong className="detail-id">
                    {selectedPrediction.predictionId}
                  </strong>
                </div>

                <div>
                  <span>Late delivery probability</span>
                  <strong>
                    {formatPercentage(
                      selectedPrediction.lateDeliveryProbability,
                    )}
                  </strong>
                </div>

                <div>
                  <span>Risk threshold</span>
                  <strong>
                    {formatPercentage(selectedPrediction.riskThreshold)}
                  </strong>
                </div>

                <div>
                  <span>Risk level</span>
                  <strong>{selectedPrediction.riskLevel}</strong>
                </div>

                <div>
                  <span>High-risk decision</span>
                  <strong>
                    {selectedPrediction.isHighRisk ? 'Yes' : 'No'}
                  </strong>
                </div>

                <div>
                  <span>Model version</span>
                  <strong>{selectedPrediction.modelVersion}</strong>
                </div>

                <div>
                  <span>Created at</span>
                  <strong>
                    {formatDate(selectedPrediction.createdAtUtc)}
                  </strong>
                </div>
              </div>
            </div>
          )}
        </section>


        <section className="next-step-banner">
          <div className="next-step-icon">✓</div>

          <div>
            <strong>Order-level prediction workflow connected</strong>
            <p>
              Search Olist reference records, submit order details,
              generate delivery risk predictions and review saved results.
            </p>
          </div>

          <span className="coming-soon">INTEGRATED</span>
        </section>


        <footer className="footer">
          <span>ShipSure · ML-Powered Logistics Intelligence</span>
          <span>Development environment</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
