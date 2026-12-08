import { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  Camera,
  Check,
  ClipboardList,
  Database,
  FileCheck2,
  FlaskConical,
  Info,
  Layers,
  LoaderCircle,
  LogOut,
  Plus,
  Search,
  ShieldCheck,
  Trash2,
  X,
} from "lucide-react";
import { api, humanize, message, productName, strength } from "./api";
import type {
  AuditReport,
  EvidenceSource,
  Finding,
  Health,
  Product,
} from "./api";
import { Matching, References } from "./Research";
import { PhotoInspection } from "./PhotoInspection";

type Page =
  "review" | "catalog" | "photo" | "matching" | "references" | "scope";
type Entry =
  | { id: string; kind: "product"; product: Product; confirmed: boolean }
  | { id: string; kind: "unresolved"; name: string; confirmed: false };
export type Evidence = {
  title: string;
  sources: EvidenceSource[];
  detail?: string;
};
const navigation = [
  { page: "review", name: "Medication review", icon: ClipboardList },
  { page: "catalog", name: "Product catalog", icon: Database },
  { page: "photo", name: "Photo inspection", icon: Camera },
  { page: "matching", name: "Imprint matching", icon: Search },
  { page: "references", name: "Reference collections", icon: Layers },
  { page: "scope", name: "Scope & sources", icon: Info },
] as const;
const titles: Record<Page, [string, string]> = {
  review: [
    "Medication review",
    "Build a medication list. Review identities. Inspect the evidence.",
  ],
  catalog: [
    "Product catalog",
    "Find the exact product using its name, strength and manufacturer.",
  ],
  photo: [
    "Photo inspection",
    "Check a single photo and carry your own observations into imprint research.",
  ],
  matching: [
    "Manual imprint matching",
    "Explore candidates from observations you enter yourself.",
  ],
  references: [
    "Reference collections",
    "Inspect the readiness and review evidence behind the research catalog.",
  ],
  scope: [
    "Scope & sources",
    "Understand what this research prototype can assess today.",
  ],
};

export default function App({
  onLogout,
  username,
}: {
  onLogout?: () => void;
  username?: string;
}) {
  const [page, setPage] = useState<Page>("review");
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [entries, setEntries] = useState<Entry[]>([]);
  const [unresolvedName, setUnresolvedName] = useState("");
  const [resolveId, setResolveId] = useState<string | null>(null);
  const [photoObservations, setPhotoObservations] = useState({
    imprint_front: "",
    imprint_back: "",
    color: "",
    shape: "",
  });
  const [report, setReport] = useState<AuditReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [auditError, setAuditError] = useState("");
  const [notice, setNotice] = useState("");
  const [evidence, setEvidence] = useState<Evidence | null>(null);
  const auditController = useRef<AbortController | null>(null);
  const revision = useRef(0);
  const resultHeading = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    setHealth(null);
    setHealthError("");
    api
      .health(controller.signal)
      .then(setHealth)
      .catch((error) => {
        if (!controller.signal.aborted) {
          setHealth(null);
          setHealthError(message(error));
        }
      });
    return () => controller.abort();
  }, [refresh]);
  useEffect(() => () => auditController.current?.abort(), []);
  useEffect(() => {
    if (report) resultHeading.current?.focus();
  }, [report]);

  function updateEntries(next: Entry[], text: string) {
    revision.current++;
    auditController.current?.abort();
    setBusy(false);
    setReport(null);
    setAuditError("");
    setEvidence(null);
    setNotice(
      report || busy
        ? `${text} List changed. Run another check for current findings.`
        : text,
    );
    setEntries(next);
  }
  function add(product: Product) {
    if (resolveId) {
      const target = entries.find((entry) => entry.id === resolveId);
      if (target?.kind === "unresolved") {
        updateEntries(
          entries.map((entry) =>
            entry.id === resolveId
              ? {
                  id: entry.id,
                  kind: "product" as const,
                  product,
                  confirmed: false,
                }
              : entry,
          ),
          `${target.name} linked to ${productName(product)}. Review the identity before checking.`,
        );
        setResolveId(null);
        setPage("review");
        return;
      }
      setResolveId(null);
    }
    if (entries.length >= 50) {
      setNotice("The review list is limited to 50 entries.");
      return;
    }
    updateEntries(
      [
        ...entries,
        { id: crypto.randomUUID(), kind: "product", product, confirmed: false },
      ],
      `${productName(product)} added. Identity review is still required.`,
    );
  }
  function addUnresolved(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const name = unresolvedName.trim();
    if (!name || entries.length >= 50) return;
    updateEntries(
      [
        ...entries,
        { id: crypto.randomUUID(), kind: "unresolved", name, confirmed: false },
      ],
      `${name} added as unresolved. It will be excluded from findings.`,
    );
    setUnresolvedName("");
  }
  async function audit() {
    auditController.current?.abort();
    const controller = new AbortController();
    auditController.current = controller;
    const currentRevision = revision.current;
    setBusy(true);
    setAuditError("");
    setReport(null);
    setEvidence(null);
    setNotice("");
    try {
      const result = await api.audit(
        {
          medications: entries.map((entry) => ({
            entry_id: entry.id,
            product_id:
              entry.kind === "product"
                ? entry.product.product_id
                : `unresolved:${entry.id}`,
            identity_confirmed: entry.confirmed,
          })),
        },
        controller.signal,
      );
      if (!controller.signal.aborted && revision.current === currentRevision)
        setReport(result);
    } catch (error) {
      if (!controller.signal.aborted) setAuditError(message(error));
    } finally {
      if (!controller.signal.aborted && revision.current === currentRevision)
        setBusy(false);
    }
  }
  function inspect(product: Product) {
    setEvidence({
      title: productName(product),
      detail: `Catalog snapshot: ${product.snapshot_id}`,
      sources: [
        product.source,
        ...product.ingredients.flatMap((i) =>
          i.normalization_source ? [i.normalization_source] : [],
        ),
      ],
    });
  }
  const confirmed = entries.filter(
    (e) => e.kind === "product" && e.confirmed,
  ).length;
  const resolveEntry = entries.find((entry) => entry.id === resolveId);
  return (
    <div className="app-shell">
      <a className="skip-link" href="#main">
        Skip to workspace
      </a>
      <aside className="sidebar">
        <a
          className="brand"
          href="#"
          onClick={(event) => {
            event.preventDefault();
            setPage("review");
          }}
        >
          <span className="brand-symbol">
            <ShieldCheck size={25} />
          </span>
          <span>
            RxSentinel<small>RESEARCH WORKSPACE</small>
          </span>
        </a>
        <div className="nav-label">WORKSPACE</div>
        <nav aria-label="Workspace">
          {navigation.map(({ page: target, name, icon: Icon }) => (
            <button
              key={target}
              aria-current={page === target ? "page" : undefined}
              className={page === target ? "nav-item active" : "nav-item"}
              onClick={() => {
                setPage(target);
                if (target !== "catalog") setResolveId(null);
                setEvidence(null);
              }}
            >
              <Icon size={19} />
              {name}
              {target === "review" && entries.length > 0 && (
                <span className="nav-count">{entries.length}</span>
              )}
            </button>
          ))}
        </nav>
        <div className="sidebar-note">
          <FlaskConical size={22} />
          <strong>A research companion</strong>
          <p>Evidence for review, with uncertainty kept visible.</p>
          <button className="text-button" onClick={() => setPage("scope")}>
            Explore the scope <ArrowRight size={14} />
          </button>
        </div>
        <div className="sidebar-footer">
          <span className="status-dot" />
          {username || "Local session"}
          <small>Your list stays in this tab.</small>
          {onLogout && (
            <button className="text-button logout-button" onClick={onLogout}>
              <LogOut size={14} /> Sign out
            </button>
          )}
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <span>
            Workspace <span className="slash">/</span> {titles[page][0]}
          </span>
          <span className="research-badge">
            <FlaskConical size={14} />
            Research prototype
          </span>
        </header>
        <main id="main" className="main" tabIndex={-1}>
          <div className="page-heading">
            <div>
              <div className="eyebrow">REVIEW WITH EVIDENCE</div>
              <h1>{titles[page][0]}</h1>
              <p>{titles[page][1]}</p>
            </div>
            <button
              className="secondary compact"
              onClick={() => setRefresh((r) => r + 1)}
            >
              Refresh status
            </button>
          </div>
          {healthError && (
            <div role="alert" className="alert error">
              <Info size={20} />
              <div>
                <strong>Service unavailable</strong>
                <p>{healthError}</p>
              </div>
            </div>
          )}
          {health && !health.catalog_ready && (
            <div role="alert" className="alert warning">
              The catalog is empty. Import product metadata before reviewing
              medications.
            </div>
          )}
          <div className="stat-grid">
            <Stat
              icon={<Database size={19} />}
              label="Catalog products"
              value={health ? String(health.catalog_product_count) : "—"}
              note={
                health?.catalog_ready
                  ? "Product metadata available"
                  : healthError
                    ? "Service unavailable"
                    : health
                      ? "Catalog not ready"
                      : "Connecting to service"
              }
            />
            <Stat
              icon={<FileCheck2 size={19} />}
              label="Review list"
              value={String(entries.length)}
              note={`${confirmed} reviewed · ${entries.length - confirmed} pending`}
            />
            <Stat
              icon={<ShieldCheck size={19} />}
              label="Documented rules"
              value={health ? String(health.interaction_rule_count) : "—"}
              note="Limited curated coverage"
            />
            <Stat
              icon={<FlaskConical size={19} />}
              label="Photo identification"
              value={
                health?.photo_identification_available
                  ? "Available"
                  : health
                    ? "Unavailable"
                    : "—"
              }
              note="Manual review supported"
            />
          </div>
          <div className="content-grid">
            <div className="main-column">
              {page !== "review" && notice && (
                <div className="alert" role="status">
                  {notice}
                  <button
                    className="text-button"
                    onClick={() => setPage("review")}
                  >
                    Open medication review <ArrowRight size={15} />
                  </button>
                </div>
              )}
              {(page === "review" || page === "catalog") && (
                <Catalog
                  key={page}
                  onAdd={add}
                  onInspect={inspect}
                  full={entries.length >= 50 && !resolveId}
                  refresh={refresh}
                  pageSize={page === "catalog" ? 12 : 6}
                  resolveName={
                    page === "catalog" && resolveEntry?.kind === "unresolved"
                      ? resolveEntry.name
                      : undefined
                  }
                />
              )}
              {page === "review" && (
                <>
                  <section className="card unresolved-card">
                    <div className="section-heading">
                      <div>
                        <h2>Can't find a medication?</h2>
                        <p>
                          Keep it on your list as unresolved so the assessment
                          shows the gap.
                        </p>
                      </div>
                    </div>
                    <form className="unresolved-form" onSubmit={addUnresolved}>
                      <label htmlFor="unresolved-name">
                        Name from packaging or your medication record
                      </label>
                      <div>
                        <input
                          id="unresolved-name"
                          maxLength={100}
                          value={unresolvedName}
                          onChange={(event) =>
                            setUnresolvedName(event.target.value)
                          }
                          placeholder="Enter the medication name"
                        />
                        <button
                          className="secondary"
                          disabled={
                            !unresolvedName.trim() || entries.length >= 50
                          }
                        >
                          <Plus size={15} />
                          Add unresolved
                        </button>
                      </div>
                    </form>
                  </section>
                  <section className="card list-card">
                    <div className="section-heading">
                      <div>
                        <h2>
                          Your medication list{" "}
                          <span className="count">{entries.length}</span>
                        </h2>
                        <p>
                          One entry per medication on your list, not per
                          photographed pill.
                        </p>
                      </div>
                      <span className="tag">Current session</span>
                    </div>
                    {entries.length === 0 ? (
                      <div className="empty-state">
                        <div className="empty-icon">
                          <ClipboardList size={28} />
                        </div>
                        <h3>Start with your medication list</h3>
                        <p>
                          Search the catalog above and add a product.
                          <br />
                          Then check its identity against packaging or records.
                        </p>
                      </div>
                    ) : (
                      <div className="medication-list">
                        {entries.map((entry, index) => (
                          <article key={entry.id} className="medication-row">
                            <span className="entry-number">
                              {String(index + 1).padStart(2, "0")}
                            </span>
                            <div className="entry-body">
                              <div className="entry-title">
                                <h3>
                                  {entry.kind === "product"
                                    ? productName(entry.product)
                                    : entry.name}
                                </h3>
                                <span
                                  className={`tag ${entry.confirmed ? "reviewed" : "pending"}`}
                                >
                                  {entry.kind === "unresolved"
                                    ? "Unresolved"
                                    : entry.confirmed
                                      ? "Identity reviewed"
                                      : "Review required"}
                                </span>
                              </div>
                              {entry.kind === "product" ? (
                                <>
                                  <p>
                                    {entry.product.generic_name} ·{" "}
                                    {strength(entry.product)} ·{" "}
                                    {entry.product.dosage_form}
                                  </p>
                                  <small>
                                    {(entry.product.manufacturers ?? []).join(
                                      ", ",
                                    ) || "Manufacturer not recorded"}{" "}
                                    · NDC {entry.product.product_ndc}
                                  </small>
                                  {entry.product.ingredients.some(
                                    (i) => !i.rxcui,
                                  ) && (
                                    <p className="inline-warning">
                                      Ingredient mapping incomplete; this entry
                                      will be excluded.
                                    </p>
                                  )}
                                  <label className="confirmation">
                                    <input
                                      type="checkbox"
                                      checked={entry.confirmed}
                                      onChange={(event) =>
                                        updateEntries(
                                          entries.map((e) =>
                                            e.id === entry.id &&
                                            e.kind === "product"
                                              ? {
                                                  ...e,
                                                  confirmed:
                                                    event.target.checked,
                                                }
                                              : e,
                                          ),
                                          "Identity review updated.",
                                        )
                                      }
                                    />
                                    I reviewed this product against packaging or
                                    medication records
                                  </label>
                                </>
                              ) : (
                                <p className="inline-warning">
                                  No catalog product selected. This entry will
                                  be excluded until resolved.
                                </p>
                              )}
                            </div>
                            <div className="entry-actions">
                              {entry.kind === "product" && (
                                <button
                                  className="icon-button"
                                  aria-label={`View sources for entry ${index + 1}`}
                                  onClick={() => inspect(entry.product)}
                                >
                                  <Info size={18} />
                                </button>
                              )}
                              {entry.kind === "unresolved" && (
                                <button
                                  className="secondary compact"
                                  onClick={() => {
                                    setResolveId(entry.id);
                                    setPage("catalog");
                                  }}
                                >
                                  Find product
                                </button>
                              )}
                              <button
                                className="icon-button remove"
                                aria-label={`Remove entry ${index + 1}`}
                                onClick={() =>
                                  updateEntries(
                                    entries.filter((e) => e.id !== entry.id),
                                    "Medication entry removed.",
                                  )
                                }
                              >
                                <Trash2 size={17} />
                              </button>
                            </div>
                          </article>
                        ))}
                      </div>
                    )}
                    <div className="list-footer">
                      <p>
                        <Info size={16} />
                        Unconfirmed identities remain visible and are excluded
                        from findings.
                      </p>
                      <button
                        className="primary"
                        disabled={
                          !entries.length ||
                          busy ||
                          !health?.catalog_ready ||
                          !!healthError
                        }
                        onClick={audit}
                      >
                        {busy ? (
                          <LoaderCircle className="spin" size={17} />
                        ) : (
                          <ShieldCheck size={17} />
                        )}{" "}
                        {busy ? "Checking entries…" : "Check medication list"}
                        <ArrowRight size={16} />
                      </button>
                    </div>
                  </section>
                  <div className="live-notice" role="status">
                    {notice}
                  </div>
                  {auditError && (
                    <div className="alert error" role="alert">
                      {auditError}{" "}
                      <button className="text-button" onClick={audit}>
                        Retry check
                      </button>
                    </div>
                  )}
                  {report && (
                    <section className="card findings">
                      <div className="section-heading">
                        <div>
                          <div className="eyebrow">CHECK RESULTS</div>
                          <h2 ref={resultHeading} tabIndex={-1}>
                            {report.status === "findings_require_review"
                              ? "Findings require review"
                              : report.status === "insufficient_data"
                                ? "Insufficient data"
                                : "No matching findings in the limited rules"}
                          </h2>
                          <p>
                            {report.included_entry_ids.length} included ·{" "}
                            {report.excluded_entries.length} excluded ·{" "}
                            {report.evaluated_distinct_ingredient_pairs}{" "}
                            ingredient pairs evaluated
                          </p>
                        </div>
                      </div>
                      {report.excluded_entries.length > 0 && (
                        <div className="alert warning">
                          <div>
                            <strong>Assessment incomplete</strong>
                            {report.excluded_entries.map((e) => (
                              <p key={e.entry_id}>
                                {entryLabel(e.entry_id, entries)}:{" "}
                                {entries.find(
                                  (entry) => entry.id === e.entry_id,
                                )?.kind === "unresolved"
                                  ? "unresolved identity; excluded"
                                  : humanize(e.reason)}
                              </p>
                            ))}
                          </div>
                        </div>
                      )}
                      {!report.findings.length && (
                        <p className="no-findings">
                          {report.status === "insufficient_data"
                            ? "Review identities and resolve excluded entries before checking again."
                            : "No finding was produced. This does not establish that the regimen is safe."}
                        </p>
                      )}
                      {report.findings.map((finding, index) => (
                        <FindingCard
                          key={index}
                          finding={finding}
                          entries={entries}
                          onEvidence={() =>
                            setEvidence({
                              title: finding.title,
                              detail: finding.validation_status
                                ? humanize(finding.validation_status)
                                : "Catalog and ingredient mapping evidence",
                              sources: finding.sources,
                            })
                          }
                        />
                      ))}
                      <details className="coverage">
                        <summary>Coverage & assessment details</summary>
                        <p>
                          Rule set: {report.rule_set_version} ·{" "}
                          {humanize(report.interaction_coverage)}
                        </p>
                        <p>
                          Catalog snapshots:{" "}
                          {report.catalog_snapshots.join(", ") ||
                            "None included"}
                        </p>
                        <p>
                          {report.pairs_without_documented_rules.length}{" "}
                          ingredient pairs have no documented rule.
                        </p>
                        {report.pairs_without_documented_rules.length > 0 && (
                          <ul>
                            {report.pairs_without_documented_rules.map(
                              ([a, b]) => (
                                <li key={`${a}-${b}`}>
                                  RxNorm {a} / {b}
                                </li>
                              ),
                            )}
                          </ul>
                        )}
                        <ul>
                          {report.limitations.map((text) => (
                            <li key={text}>{text}</li>
                          ))}
                        </ul>
                      </details>
                    </section>
                  )}
                </>
              )}
              {page === "photo" && (
                <PhotoInspection
                  onMatch={(observations) => {
                    setPhotoObservations(observations);
                    setPage("matching");
                  }}
                />
              )}
              {page === "matching" && (
                <Matching
                  key={JSON.stringify(photoObservations)}
                  initialObservations={photoObservations}
                  onAdd={add}
                  full={entries.length >= 50}
                  onEvidence={setEvidence}
                />
              )}
              {page === "references" && <References onEvidence={setEvidence} />}
              {page === "scope" && <Scope health={health} />}
            </div>
            <EvidencePanel
              evidence={evidence}
              onClose={() => setEvidence(null)}
              health={health}
            />
          </div>
          <footer className="main-footer">
            <span>
              <ShieldCheck size={14} />
              RxSentinel · Evidence-backed medication review
            </span>
            <span>Research scope · U.S. product catalog</span>
          </footer>
        </main>
      </div>
    </div>
  );
}

function Stat({
  icon,
  label,
  value,
  note,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  note: string;
}) {
  return (
    <div className="stat">
      <div className="stat-label">
        {label}
        <span>{icon}</span>
      </div>
      <strong>{value}</strong>
      <small>{note}</small>
    </div>
  );
}

export function Catalog({
  onAdd,
  onInspect,
  full,
  refresh,
  pageSize = 6,
  resolveName,
}: {
  onAdd: (p: Product) => void;
  onInspect: (p: Product) => void;
  full: boolean;
  refresh: number;
  pageSize?: number;
  resolveName?: string;
}) {
  const [query, setQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const [products, setProducts] = useState<Product[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError("");
    setProducts([]);
    const timer = setTimeout(() => {
      api
        .products(query, offset, controller.signal, pageSize)
        .then((rows) => {
          if (!controller.signal.aborted) setProducts(rows);
        })
        .catch((e) => {
          if (!controller.signal.aborted) setError(message(e));
        })
        .finally(() => {
          if (!controller.signal.aborted) setLoading(false);
        });
    }, 200);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [query, offset, retry, refresh, pageSize]);
  return (
    <section className="card catalog-card">
      <div className="section-heading">
        <div>
          <h2>
            {resolveName ? `Resolve ${resolveName}` : "Find a medication"}
          </h2>
          <p>Choose the product that matches your packaging or records.</p>
        </div>
        <span className="tag">Catalog search</span>
      </div>
      <div className="search-bar">
        <Search size={19} />
        <input
          aria-label="Search medications"
          placeholder="Search a brand or generic name…"
          maxLength={120}
          value={query}
          onChange={(event) => {
            setQuery(event.target.value);
            setOffset(0);
            setLoading(true);
            setProducts([]);
          }}
        />
        {query && (
          <button
            className="icon-button"
            aria-label="Clear search"
            onClick={() => {
              setQuery("");
              setOffset(0);
              setLoading(true);
              setProducts([]);
            }}
          >
            <X size={17} />
          </button>
        )}
      </div>
      {loading ? (
        <p className="loading" role="status">
          <LoaderCircle className="spin" size={18} />
          Searching the catalog…
        </p>
      ) : error ? (
        <div role="alert" className="alert error">
          {error}
          <button
            className="text-button"
            onClick={() => setRetry((n) => n + 1)}
          >
            Retry search
          </button>
        </div>
      ) : products.length === 0 ? (
        <div className="small-empty">
          <Search size={24} />
          <h3>No products found</h3>
          <p>
            {query
              ? "Try another brand or generic name. Catalog coverage is limited."
              : "No products are available on this page."}
          </p>
        </div>
      ) : (
        <div className="product-grid">
          {products.map((product) => (
            <article key={product.product_id} className="product-card">
              <div className="product-top">
                <span className="product-mark">
                  <span />
                </span>
                <button
                  className="icon-button"
                  onClick={() => onInspect(product)}
                  aria-label={`View sources for ${productName(product)}`}
                >
                  <Info size={17} />
                </button>
              </div>
              <h3>{productName(product)}</h3>
              <p>{product.generic_name}</p>
              <div className="product-strength">
                {strength(product)} <span>· {product.dosage_form}</span>
              </div>
              <small>
                {(product.manufacturers ?? []).join(", ") ||
                  "Manufacturer not recorded"}
              </small>
              <div className="product-bottom">
                <span>NDC {product.product_ndc}</span>
                <button
                  className="add-button"
                  disabled={full}
                  onClick={() => onAdd(product)}
                  aria-label={`${resolveName ? "Resolve with" : "Add"} ${productName(product)} ${product.product_ndc}`}
                >
                  <Plus size={15} />
                  {resolveName ? "Select" : "Add"}
                </button>
              </div>
            </article>
          ))}
        </div>
      )}
      <div className="pagination">
        <span>
          {loading
            ? "Loading…"
            : `Showing ${products.length ? offset + 1 : 0}–${offset + products.length}`}{" "}
          · 50-entry review limit
        </span>
        <div>
          <button
            className="secondary compact"
            disabled={offset === 0 || loading}
            onClick={() => setOffset((n) => Math.max(0, n - pageSize))}
          >
            Previous
          </button>
          <button
            className="secondary compact"
            disabled={products.length < pageSize || loading || !!error}
            onClick={() => setOffset((n) => n + pageSize)}
          >
            Next
          </button>
        </div>
      </div>
    </section>
  );
}

function entryLabel(id: string, entries: Entry[]) {
  const index = entries.findIndex((e) => e.id === id);
  return index >= 0
    ? `Entry ${index + 1}: ${entries[index].kind === "product" ? productName(entries[index].product) : entries[index].name}`
    : id;
}
function FindingCard({
  finding,
  entries,
  onEvidence,
}: {
  finding: Finding;
  entries: Entry[];
  onEvidence: () => void;
}) {
  return (
    <article className="finding">
      <div className="finding-type">
        <span className="finding-icon">
          <FileCheck2 size={18} />
        </span>
        {finding.kind === "possible_duplicate_ingredient"
          ? "Possible ingredient duplication"
          : "Documented interaction"}
      </div>
      <h3>{finding.title}</h3>
      <p>{finding.description}</p>
      <div className="recommendation">
        <strong>Review guidance</strong>
        <p>{finding.recommendation}</p>
      </div>
      <p className="related-entries">
        {finding.entry_ids.map((id) => entryLabel(id, entries)).join(" · ")}
      </p>
      <button className="text-button" onClick={onEvidence}>
        Inspect evidence ({finding.sources.length})<ArrowRight size={15} />
      </button>
      {finding.rule_id && (
        <small className="rule-id">Rule: {finding.rule_id}</small>
      )}
    </article>
  );
}

function EvidencePanel({
  evidence,
  onClose,
  health,
}: {
  evidence: Evidence | null;
  onClose: () => void;
  health: Health | null;
}) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (evidence) heading.current?.focus();
  }, [evidence]);
  return (
    <aside className="context-column" aria-label="Evidence and scope">
      <section className="card evidence-panel">
        <div className="section-heading">
          <h2 ref={heading} tabIndex={-1}>
            {evidence ? "Source evidence" : "A clear review process"}
          </h2>
          {evidence && (
            <button
              className="icon-button"
              aria-label="Close evidence"
              onClick={onClose}
            >
              <X size={17} />
            </button>
          )}
        </div>
        {evidence ? (
          <>
            <h3>{evidence.title}</h3>
            {evidence.detail && <p className="muted">{evidence.detail}</p>}
            <div className="source-list">
              {evidence.sources.map((source, index) => (
                <div className="source" key={`${source.url}-${index}`}>
                  <span className="eyebrow">SOURCE {index + 1}</span>
                  <strong>{source.name}</strong>
                  {source.section && <p>Section {source.section}</p>}
                  <small>
                    Retrieved {new Date(source.retrieved_at).toLocaleString()}
                  </small>
                  <a
                    href={safeUrl(source.url)}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    Open source <ArrowRight size={14} />
                  </a>
                </div>
              ))}
            </div>
          </>
        ) : (
          <>
            <p className="muted">
              A catalog match is the beginning of a review.
            </p>
            <ol className="steps">
              <li>
                <span>1</span>
                <div>
                  <strong>Find the exact product</strong>
                  <p>Compare name, strength, form and manufacturer.</p>
                </div>
              </li>
              <li>
                <span>2</span>
                <div>
                  <strong>Review its identity</strong>
                  <p>
                    Check packaging or medication records before confirming.
                  </p>
                </div>
              </li>
              <li>
                <span>3</span>
                <div>
                  <strong>Inspect the findings</strong>
                  <p>Read sources, exclusions and coverage together.</p>
                </div>
              </li>
            </ol>
            <div className="context-callout">
              <Info size={18} />
              <p>
                Unconfirmed products remain excluded. You can update entries and
                check again.
              </p>
            </div>
          </>
        )}
      </section>
      <section className="scope-card">
        <div className="eyebrow">KEEP THE SCOPE VISIBLE</div>
        <h3>Evidence has limits.</h3>
        <p>
          {health
            ? `${health.interaction_rule_count} documented interaction rule${health.interaction_rule_count === 1 ? "" : "s"}. `
            : ""}
          The current rules do not cover every interaction.
        </p>
        <p>No matching finding does not establish medication safety.</p>
        <span className="scope-line">
          <FlaskConical size={15} />
          Research use · Human review required
        </span>
      </section>
    </aside>
  );
}
function safeUrl(value: string) {
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) ? url.href : undefined;
  } catch {
    return undefined;
  }
}

function Scope({ health }: { health: Health | null }) {
  return (
    <section className="card scope-page">
      <div className="section-heading">
        <h2>Current capabilities</h2>
        <FlaskConical size={20} />
      </div>
      <div className="capability">
        <Check size={19} />
        <div>
          <h3>Reviewed medication audits</h3>
          <p>
            Search products, explicitly review identities, and check for
            possible ingredient duplication and documented interactions.
          </p>
        </div>
      </div>
      <div className="capability">
        <Check size={19} />
        <div>
          <h3>Experimental photo inspection</h3>
          <p>
            Inspect a single, separated object on a plain background. The crop
            is a quality aid and cannot establish medication identity.
          </p>
        </div>
      </div>
      <div className="capability">
        <Check size={19} />
        <div>
          <h3>Manual imprint research</h3>
          <p>
            Enter observations to search eligible reviewed references.
            Candidates need human review; evidence points are not probabilities.
          </p>
        </div>
      </div>
      <div className="capability">
        <Check size={19} />
        <div>
          <h3>Reference readiness inspection</h3>
          <p>
            Read collection requirements, label checks and identity/reuse review
            history. Approvals and photo intake use the existing offline
            research workflow.
          </p>
        </div>
      </div>
      <div className="alert warning">
        <Info size={19} />
        <div>
          <strong>Photo identification is unavailable</strong>
          <p>
            Upload jobs, automatic pill identification, OCR and calibrated
            acceptance are not exposed by the current service.
          </p>
        </div>
      </div>
      <h2>What an audit leaves out</h2>
      <ul className="scope-list">
        <li>Dose appropriateness, schedules and prescription changes.</li>
        <li>Allergies, patient history and organ function.</li>
        <li>Authenticity or independent verification of a product identity.</li>
        <li>Interactions outside the limited documented rules.</li>
        <li>
          Products absent from the catalog or with unresolved ingredient
          mappings.
        </li>
      </ul>
      <h2>Sources & versions</h2>
      <p>
        Product metadata comes from openFDA. Exact RxNorm mappings support
        ingredient normalization. The initial warfarin/aspirin rule cites a
        DailyMed label. Open a product or finding's evidence to inspect its
        actual sources.
      </p>
      <dl className="details-grid">
        <dt>Catalog scope</dt>
        <dd>
          U.S. products; coverage does not establish equivalence in other
          markets.
        </dd>
        <dt>Active rule set</dt>
        <dd>{health?.rule_set_version || "Service status unavailable"}</dd>
        <dt>Rule count</dt>
        <dd>{health?.interaction_rule_count ?? "Unknown"}</dd>
        <dt>Session storage</dt>
        <dd>
          List held in memory. Reloading clears it; no browser storage is used.
        </dd>
      </dl>
      <p className="muted">
        This is a research prototype. Findings support review and do not
        prescribe or establish that a regimen is safe.
      </p>
    </section>
  );
}
