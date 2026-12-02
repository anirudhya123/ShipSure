
import { useEffect, useState } from 'react';
import {
  api,
  type ReferenceKind,
  type ReferenceOption,
} from './services/api';
import './ReferenceSearchInput.css';

type Props = {
  kind: ReferenceKind;
  label: string;
  placeholder: string;
  onSelect: (id: string | null) => void;
};

function ReferenceSearchInput({
  kind,
  label,
  placeholder,
  onSelect,
}: Props) {
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState(false);
  const [options, setOptions] = useState<ReferenceOption[]>([]);
  const [loading, setLoading] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);

  useEffect(() => {
    const searchTerm = query.trim();

    if (selected || searchTerm.length < 2) {
      return;
    }

    let active = true;
    const controller = new AbortController();

    const timeout = window.setTimeout(() => {
      setLoading(true);
      setSearchError(null);

      api.searchReferences(kind, searchTerm, controller.signal)
        .then((results) => {
          if (active) {
            setOptions(results);
            setHasSearched(true);
          }
        })
        .catch((error: unknown) => {
          if (active && !controller.signal.aborted) {
            setOptions([]);
            setHasSearched(true);
            setSearchError(
              error instanceof Error
                ? error.message
                : 'Reference search failed.',
            );
          }
        })
        .finally(() => {
          if (active) {
            setLoading(false);
          }
        });
    }, 300);

    return () => {
      active = false;
      window.clearTimeout(timeout);
      controller.abort();
    };
  }, [kind, query, selected]);

  function handleChange(value: string) {
    setQuery(value);
    setSelected(false);
    setOptions([]);
    setHasSearched(false);
    setSearchError(null);
    onSelect(null);
  }

  function handleSelect(option: ReferenceOption) {
    setQuery(option.label);
    setSelected(true);
    setOptions([]);
    setHasSearched(false);
    setSearchError(null);
    onSelect(option.id);
  }

  const canShowResults =
    !selected && query.trim().length >= 2;

  return (
    <div className="reference-search">
      <label className="form-field">
        <span>{label}</span>

        <input
          type="text"
          value={query}
          onChange={(event) => handleChange(event.target.value)}
          placeholder={placeholder}
          autoComplete="off"
          required
          aria-autocomplete="list"
          aria-expanded={canShowResults && options.length > 0}
        />
      </label>

      {canShowResults && (
        <div className="reference-search-panel">
          {loading && (
            <div className="reference-search-message">
              Searching reference data...
            </div>
          )}

          {!loading && searchError && (
            <div className="reference-search-error">
              {searchError}
            </div>
          )}

          {!loading && !searchError && options.length > 0 && (
            <div className="reference-search-options" role="listbox">
              {options.map((option) => (
                <button
                  type="button"
                  className="reference-search-option"
                  key={option.id}
                  role="option"
                  aria-selected={false}
                  onClick={() => handleSelect(option)}
                >
                  <strong>{option.label}</strong>
                  <small>{option.detail}</small>
                </button>
              ))}
            </div>
          )}

          {!loading &&
            !searchError &&
            hasSearched &&
            options.length === 0 && (
              <div className="reference-search-message">
                No matching records found.
              </div>
            )}
        </div>
      )}

      {!selected && query.trim().length > 0 && query.trim().length < 2 && (
        <span className="reference-search-hint">
          Enter at least two characters to search.
        </span>
      )}

      {selected && (
        <span className="reference-search-selected">
          Reference selected. Edit the field to change it.
        </span>
      )}
    </div>
  );
}

export default ReferenceSearchInput;
