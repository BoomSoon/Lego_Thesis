# ============================================================================
# BRICKECONOMY API INTEGRATION
# ============================================================================

suppressPackageStartupMessages({
  library(rvest)
  library(dplyr)
  library(httr)
  library(stringr)
  library(jsonlite)
  library(tidyr)
  library(purrr)
})

cat("========================================\n")
cat("LOADING YOUR LEGO DATASET\n")
cat("========================================\n")

# Brickset dataset
data("legosets", package = "brickset")

exclude_keywords <- c(
  "Duplo", "Gear", "Key Chain", "Keychain", "Magnet", "Bracelet", "Jewelry",
  "Watch", "Clock", "Storage", "Bag", "Wallet", "Stationery", "Baby", "Explore",
  "Fabuland", "Scala", "Belville", "4 Juniors", "Jack Stone", "Book", "DVD",
  "CD", "Video Game", "Supplemental", "Service Pack", "Dots", "Bulk Bricks",
  "Classic", "accessories", "Calendar", "Collectable Minifigures", "Magazine",
  "Gift", "Education", "Educational", "Clikits", "Dimensions"
)

sets_filtered <- legosets %>%
  filter(!is.na(pieces), pieces >= 4) %>%
  filter(
    !grepl(paste(exclude_keywords, collapse = "|"), theme, ignore.case = TRUE),
    !grepl(paste(exclude_keywords, collapse = "|"), subtheme, ignore.case = TRUE),
    !grepl(paste(exclude_keywords, collapse = "|"), name, ignore.case = TRUE),
    !grepl(paste(exclude_keywords, collapse = "|"), themeGroup, ignore.case = TRUE)
  ) %>%
  mutate(set_number = paste0(number, "-", numberVariant)) %>%
  distinct(setID, set_number, name, year, theme, subtheme, pieces, .keep_all = TRUE)

cat("Total sets:", nrow(sets_filtered), "\n")
cat("Year range:", min(sets_filtered$year), "-", max(sets_filtered$year), "\n")
cat("========================================\n\n")

# ========================== User Configuration ================================

API_KEY <- "__________________"   # <-- your key
BASE_URL <- "https://brickeconomy.com/api/v1/set/"
REQUESTS_PER_MINUTE <- 4
DELAY_BETWEEN_REQUESTS <- 60 / REQUESTS_PER_MINUTE  # 15s
MAX_RETRIES <- 3
RETRY_BASE_WAIT <- 5  # seconds

# =========== Helper Functions — type safety & safe binding ====================


ensure_columns_exist <- function(df) {
  needed <- c("be_price_events_new", "be_price_events_used")
  for (nm in needed) {
    if (!nm %in% names(df)) df[[nm]] <- NA_character_
  }
  df
}

normalize_types <- function(df) {
  if (is.null(df) || !is.data.frame(df) || nrow(df) == 0) return(df)
  df <- ensure_columns_exist(df)
  dplyr::mutate(df,
                be_price_events_new = as.character(be_price_events_new),
                be_price_events_used = as.character(be_price_events_used)
  )
}

safe_bind_rows <- function(dfs) {
  tryCatch(dplyr::bind_rows(dfs), error = function(e) {
    message("bind_rows() failed, normalizing & retrying: ", conditionMessage(e))
    dfs2 <- lapply(dfs, normalize_types)
    all_names <- unique(unlist(lapply(dfs2, names)))
    dfs3 <- lapply(dfs2, function(x) {
      missing <- setdiff(all_names, names(x))
      for (m in missing) x[[m]] <- NA
      x[all_names]
    })
    dplyr::bind_rows(dfs3)
  })
}

# Timestamp helper for backup file names
ts_stamp <- function() format(Sys.time(), "%Y%m%d-%H%M%S")

# ============================================================================
# API FETCH WITH RETRIES
# ============================================================================

fetch_brickeconomy_data <- function(set_number, api_key) {
  url <- paste0(BASE_URL, set_number)
  attempt <- 1
  repeat {
    resp <- tryCatch({
      GET(
        url,
        add_headers("x-apikey" = api_key, "Accept" = "application/json"),
        timeout(30)
      )
    }, error = function(e) e)
    
    if (inherits(resp, "error")) {
      if (attempt >= MAX_RETRIES) {
        warning(sprintf("Network error for %s after %d attempts: %s", set_number, attempt, resp$message))
        return(NULL)
      } else {
        wait <- RETRY_BASE_WAIT * attempt
        message(sprintf("Network error for %s (attempt %d). Waiting %ds then retrying...", set_number, attempt, wait))
        Sys.sleep(wait)
        attempt <- attempt + 1
        next
      }
    }
    
    sc <- status_code(resp)
    if (sc == 200) {
      content <- content(resp, as = "parsed", type = "application/json")
      return(content$data)
    } else if (sc == 404) {
      message(sprintf("Set %s not found (404).", set_number))
      return(NULL)
    } else if (sc == 429) {
      if (attempt >= MAX_RETRIES) {
        warning(sprintf("Rate limit for %s persisted after %d attempts.", set_number, attempt))
        return(NULL)
      } else {
        wait <- max(DELAY_BETWEEN_REQUESTS, RETRY_BASE_WAIT * attempt)
        message(sprintf("Rate limit (429) for %s. Backing off %ds (attempt %d)...", set_number, wait, attempt))
        Sys.sleep(wait)
        attempt <- attempt + 1
        next
      }
    } else if (sc >= 500 && sc < 600) {
      if (attempt >= MAX_RETRIES) {
        warning(sprintf("Server error %d for %s after %d attempts.", sc, set_number, attempt))
        return(NULL)
      } else {
        wait <- RETRY_BASE_WAIT * attempt
        message(sprintf("Server error %d for %s. Waiting %ds then retrying (attempt %d)...", sc, set_number, wait, attempt))
        Sys.sleep(wait)
        attempt <- attempt + 1
        next
      }
    } else {
      warning(sprintf("HTTP %d for %s; skipping.", sc, set_number))
      return(NULL)
    }
  }
}

# ==================PARSER — JSON to characters=================================


parse_api_response <- function(api_data, set_number) {
  if (is.null(api_data)) {
    return(data.frame(
      set_number = set_number,
      api_fetch_success = FALSE,
      be_price_events_new = NA_character_,
      be_price_events_used = NA_character_,
      stringsAsFactors = FALSE
    ))
  }
  
  latest_price_new <- if (!is.null(api_data$price_events_new) && length(api_data$price_events_new) > 0) {
    api_data$price_events_new[[1]]$value
  } else NA_real_
  
  latest_price_new_date <- if (!is.null(api_data$price_events_new) && length(api_data$price_events_new) > 0) {
    api_data$price_events_new[[1]]$date
  } else NA_character_
  
  latest_price_used <- if (!is.null(api_data$price_events_used) && length(api_data$price_events_used) > 0) {
    api_data$price_events_used[[1]]$value
  } else NA_real_
  
  latest_price_used_date <- if (!is.null(api_data$price_events_used) && length(api_data$price_events_used) > 0) {
    api_data$price_events_used[[1]]$date
  } else NA_character_
  
  price_events_new_json <- if (!is.null(api_data$price_events_new) && length(api_data$price_events_new) > 0) {
    as.character(jsonlite::toJSON(api_data$price_events_new, auto_unbox = TRUE, null = "null"))
  } else NA_character_
  
  price_events_used_json <- if (!is.null(api_data$price_events_used) && length(api_data$price_events_used) > 0) {
    as.character(jsonlite::toJSON(api_data$price_events_used, auto_unbox = TRUE, null = "null"))
  } else NA_character_
  
  minifigs_list <- if (!is.null(api_data$minifigs) && length(api_data$minifigs) > 0) {
    paste(unlist(api_data$minifigs), collapse = ",")
  } else NA_character_
  
  df <- data.frame(
    set_number = set_number,
    api_fetch_success = TRUE,
    
    be_retired = ifelse(is.null(api_data$retired), NA, api_data$retired),
    be_set_number = ifelse(is.null(api_data$set_number), NA_character_, api_data$set_number),
    be_name = ifelse(is.null(api_data$name), NA_character_, api_data$name),
    be_theme = ifelse(is.null(api_data$theme), NA_character_, api_data$theme),
    be_subtheme = ifelse(is.null(api_data$subtheme), NA_character_, api_data$subtheme),
    be_year = ifelse(is.null(api_data$year), NA_integer_, as.integer(api_data$year)),
    be_pieces_count = ifelse(is.null(api_data$pieces_count), NA_integer_, as.integer(api_data$pieces_count)),
    be_availability = ifelse(is.null(api_data$availability), NA_character_, api_data$availability),
    
    be_retail_price_us = ifelse(is.null(api_data$retail_price_us), NA_real_, api_data$retail_price_us),
    be_retail_price_uk = ifelse(is.null(api_data$retail_price_uk), NA_real_, api_data$retail_price_uk),
    be_retail_price_ca = ifelse(is.null(api_data$retail_price_ca), NA_real_, api_data$retail_price_ca),
    be_retail_price_eu = ifelse(is.null(api_data$retail_price_eu), NA_real_, api_data$retail_price_eu),
    be_retail_price_au = ifelse(is.null(api_data$retail_price_au), NA_real_, api_data$retail_price_au),
    
    be_ean = ifelse(is.null(api_data$ean), NA_character_, api_data$ean),
    be_upc = ifelse(is.null(api_data$upc), NA_character_, api_data$upc),
    
    be_released_date = ifelse(is.null(api_data$released_date), NA_character_, api_data$released_date),
    be_retired_date = ifelse(is.null(api_data$retired_date), NA_character_, api_data$retired_date),
    
    be_current_value_new = ifelse(is.null(api_data$current_value_new), NA_real_, api_data$current_value_new),
    be_current_value_used = ifelse(is.null(api_data$current_value_used), NA_real_, api_data$current_value_used),
    be_current_value_used_low = ifelse(is.null(api_data$current_value_used_low), NA_real_, api_data$current_value_used_low),
    be_current_value_used_high = ifelse(is.null(api_data$current_value_used_high), NA_real_, api_data$current_value_used_high),
    
    be_forecast_value_new_2y = ifelse(is.null(api_data$forecast_value_new_2_years), NA_real_, api_data$forecast_value_new_2_years),
    be_forecast_value_new_5y = ifelse(is.null(api_data$forecast_value_new_5_years), NA_real_, api_data$forecast_value_new_5_years),
    
    be_rolling_growth_lastyear = ifelse(is.null(api_data$rolling_growth_lastyear), NA_real_, api_data$rolling_growth_lastyear),
    be_rolling_growth_12months = ifelse(is.null(api_data$rolling_growth_12months), NA_real_, api_data$rolling_growth_12months),
    
    be_minifigs_count = ifelse(is.null(api_data$minifigs_count), NA_integer_, as.integer(api_data$minifigs_count)),
    be_minifigs_list = minifigs_list,
    
    be_latest_price_new = latest_price_new,
    be_latest_price_new_date = latest_price_new_date,
    be_latest_price_used = latest_price_used,
    be_latest_price_used_date = latest_price_used_date,
    
    be_price_events_new = price_events_new_json,
    be_price_events_used = price_events_used_json,
    
    be_currency = ifelse(is.null(api_data$currency), NA_character_, api_data$currency),
    be_fetch_timestamp = Sys.time(),
    stringsAsFactors = FALSE
  )
  
  normalize_types(df)
}

# ============================ Test Fetch ======================================

test_api_fetch <- function(sets_df, api_key, n_test = 5) {
  cat("\n========================================\n")
  cat("TESTING API WITH", n_test, "SETS\n")
  cat("========================================\n\n")
  
  test_sets <- sets_df %>% arrange(desc(year)) %>% head(n_test)
  cat("Test sets:\n")
  test_sets %>% select(set_number, name, year, theme) %>% print(); cat("\n")
  
  api_results <- vector("list", nrow(test_sets))
  
  for (i in seq_len(nrow(test_sets))) {
    set_num <- test_sets$set_number[i]
    cat(sprintf("[%d/%d] Fetching: %s - %s\n", i, nrow(test_sets), set_num, test_sets$name[i]))
    
    api_data <- fetch_brickeconomy_data(set_num, api_key)
    api_results[[i]] <- tryCatch({
      parse_api_response(api_data, set_num)
    }, error = function(e) {
      warning(sprintf("Parse failure for %s: %s", set_num, conditionMessage(e)))
      data.frame(set_number = set_num, api_fetch_success = FALSE,
                 be_price_events_new = NA_character_, be_price_events_used = NA_character_)
    })
    
    if (i < nrow(test_sets)) {
      cat(sprintf("   Waiting %.1f seconds...\n", DELAY_BETWEEN_REQUESTS))
      Sys.sleep(DELAY_BETWEEN_REQUESTS)
    }
  }
  
  api_df <- safe_bind_rows(api_results)
  result <- test_sets %>% left_join(api_df, by = "set_number")
  
  cat("\n========================================\n")
  cat("TEST COMPLETE\n")
  cat("Success rate:", sum(api_df$api_fetch_success, na.rm = TRUE), "/", nrow(api_df), "\n")
  cat("========================================\n\n")
  
  result
}

# ======Fetch Function — checkpoints every 25, saver on failures========

fetch_all_sets_incremental <- function(sets_df,
                                       api_key,
                                       max_requests = 500,
                                       progress_file = "api_progress.rds",
                                       output_file   = "lego_enriched.rds",
                                       checkpoint_every = 25) {
  
  cat("\n========================================\n")
  cat("INCREMENTAL API FETCH\n")
  cat("========================================\n")
  cat("Total sets in dataset:", nrow(sets_df), "\n")
  cat("Max requests this run:", max_requests, "\n")
  cat("Rate limit:", REQUESTS_PER_MINUTE, "per minute\n\n")
  
  # Load + normalize previous progress
  if (file.exists(progress_file)) {
    cat("Loading previous progress...\n")
    previous_results <- readRDS(progress_file) |> normalize_types()
    already_fetched  <- previous_results$set_number
    cat("Already fetched:", length(already_fetched), "sets\n\n")
  } else {
    previous_results <- NULL
    already_fetched  <- character(0)
    cat("Starting fresh\n\n")
  }
  
  # Choose sets to fetch
  sets_to_fetch <- sets_df |>
    dplyr::filter(!set_number %in% already_fetched) |>
    dplyr::arrange(dplyr::desc(year), set_number) |>
    head(max_requests)
  
  if (!nrow(sets_to_fetch)) {
    cat("All sets already fetched!\n")
    return(sets_df |> dplyr::left_join(previous_results, by = "set_number"))
  }
  
  cat("Sets to fetch this run:", nrow(sets_to_fetch), "\n")
  cat("Year range:", min(sets_to_fetch$year), "-", max(sets_to_fetch$year), "\n")
  cat("Estimated time:", round(nrow(sets_to_fetch) * DELAY_BETWEEN_REQUESTS / 60, 1), "minutes\n\n")
  
  # Unified checkpoint saver (RDS + CSV + timestamped backup)
  save_checkpoint <- function(partial_list, prev_df, label) {
    cat(sprintf("  >> Checkpoint: %s\n", label))
    partial_df <- safe_bind_rows(Filter(Negate(is.null), partial_list)) |> normalize_types()
    combined   <- if (!is.null(prev_df)) safe_bind_rows(list(prev_df, partial_df)) |> normalize_types() else partial_df
    
    # Write progress RDS + CSV
    saveRDS(combined, progress_file)
    utils::write.csv(combined, sub("\\.rds$", ".csv", progress_file), row.names = FALSE)
    
    # Timestamped backup
    saveRDS(combined, sprintf("backup_%s_%s", ts_stamp(), progress_file))
    invisible(combined)
  }
  
  api_results <- vector("list", nrow(sets_to_fetch))
  start_time  <- Sys.time()
  
  # Ensure we save on unexpected stop
  on.exit({
    completed <- Filter(Negate(is.null), api_results)
    if (length(completed) > 0) save_checkpoint(completed, previous_results, "on.exit final flush")
  }, add = TRUE)
  
  for (i in seq_len(nrow(sets_to_fetch))) {
    set_num <- sets_to_fetch$set_number[i]
    
    if (i %% 10 == 0 || i == 1) {
      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
      remaining <- nrow(sets_to_fetch) - i
      eta <- remaining * DELAY_BETWEEN_REQUESTS / 60
      cat(sprintf("\n[%d/%d] Progress: %.1f%% | Elapsed: %.1f min | ETA: %.1f min\n",
                  i, nrow(sets_to_fetch), (i/nrow(sets_to_fetch))*100, elapsed, eta))
    }
    
    cat(sprintf("  %s (%d) ... ", set_num, sets_to_fetch$year[i]))
    
    one_row <- tryCatch({
      api_data <- fetch_brickeconomy_data(set_num, api_key)
      parse_api_response(api_data, set_num)
    }, error = function(e) {
      warning(sprintf("Unhandled error for %s: %s", set_num, conditionMessage(e)))
      # Immediate mini-checkpoint including this failure row
      tmp_list <- api_results
      tmp_list[[i]] <- data.frame(set_number = set_num, api_fetch_success = FALSE,
                                  be_price_events_new = NA_character_, be_price_events_used = NA_character_)
      previous_results <<- save_checkpoint(tmp_list, previous_results, sprintf("immediate after failure @%d", i))
      # Return a failure row so the loop continues
      data.frame(set_number = set_num, api_fetch_success = FALSE,
                 be_price_events_new = NA_character_, be_price_events_used = NA_character_)
    })
    
    api_results[[i]] <- one_row
    cat(if (isTRUE(one_row$api_fetch_success)) "ok\n" else "failed\n")
    
    # Periodic checkpoint every N items
    if (i %% checkpoint_every == 0) {
      previous_results <- save_checkpoint(api_results, previous_results, sprintf("%d/%d", i, nrow(sets_to_fetch)))
    }
    
    # Rate limit delay
    if (i < nrow(sets_to_fetch)) Sys.sleep(DELAY_BETWEEN_REQUESTS)
  }
  
  # Final combine + save
  new_results <- safe_bind_rows(api_results) |> normalize_types()
  all_api_data <- if (!is.null(previous_results)) {
    safe_bind_rows(list(previous_results, new_results)) |> normalize_types()
  } else new_results
  
  saveRDS(all_api_data, progress_file)
  utils::write.csv(all_api_data, sub("\\.rds$", ".csv", progress_file), row.names = FALSE)
  
  enriched_data <- sets_df |>
    dplyr::left_join(all_api_data, by = "set_number")
  
  saveRDS(enriched_data, output_file)
  utils::write.csv(enriched_data, sub("\\.rds$", ".csv", output_file), row.names = FALSE)
  
  cat("\n========================================\n")
  cat("FETCH COMPLETE\n")
  cat("========================================\n")
  cat("New sets fetched:", nrow(new_results), "\n")
  cat("Total sets with API data:", nrow(all_api_data), "\n")
  cat("Success rate:", sum(new_results$api_fetch_success, na.rm = TRUE), "/", nrow(new_results), "\n")
  cat("Remaining sets:", nrow(sets_df) - nrow(all_api_data), "\n")
  cat("\nFiles saved:\n")
  cat("  Progress (RDS):", progress_file, "\n")
  cat("  Progress (CSV):", sub("\\.rds$", ".csv", progress_file), "\n")
  cat("  Enriched (RDS):", output_file, "\n")
  cat("  Enriched (CSV):", sub("\\.rds$", ".csv", output_file), "\n")
  cat("========================================\n")
  
  enriched_data
}


# ====================== RUN API GRABBER =======================================


# Test Run - uncomment
# test_results <- test_api_fetch(sets_filtered, API_KEY, n_test = 5)

# Main run
enriched_data <- fetch_all_sets_incremental(
  sets_filtered,
  API_KEY,
  max_requests = 500,
  checkpoint_every = 25   # <-- change if you want different cadence
)

# View only in interactive sessions
if (interactive()) try(utils::View(enriched_data), silent = TRUE)


