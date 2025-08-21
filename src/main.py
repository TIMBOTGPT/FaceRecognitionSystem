@cli.command()
@click.option('--catalog-name', required=True, help='Name of the catalog')
@click.option('--output-path', required=True, type=click.Path(), help='Path to save export')
def export(catalog_name: str, output_path: str):
    """Export catalog data"""
    
    try:
        console.print(f"[bold blue]Exporting catalog: {catalog_name}[/bold blue]")
        
        catalog_manager = CatalogManager(catalog_name)
        
        if not catalog_manager._load_catalog():
            console.print(f"[bold red]Could not load catalog: {catalog_name}[/bold red]")
            sys.exit(1)
        
        success = catalog_manager.export_catalog_data(output_path)
        
        if success:
            console.print(f"[green]Catalog exported successfully to: {output_path}[/green]")
        else:
            console.print("[bold red]Export failed[/bold red]")
            sys.exit(1)
        
    except Exception as e:
        console.print(f"[bold red]Error exporting catalog: {e}[/bold red]")
        sys.exit(1)

@cli.command()
@click.option('--catalog-name', required=True, help='Name of the catalog to clean')
def cleanup(catalog_name: str):
    """Clean up and optimize a catalog"""
    
    try:
        console.print(f"[bold blue]Cleaning up catalog: {catalog_name}[/bold blue]")
        
        catalog_manager = CatalogManager(catalog_name)
        
        if not catalog_manager._load_catalog():
            console.print(f"[bold red]Could not load catalog: {catalog_name}[/bold red]")
            sys.exit(1)
        
        catalog_manager.cleanup_catalog()
        console.print("[green]Cleanup completed successfully[/green]")
        
    except Exception as e:
        console.print(f"[bold red]Error during cleanup: {e}[/bold red]")
        sys.exit(1)

@cli.command()
def config():
    """Show current system configuration"""
    
    try:
        system_config = config_manager.system_config
        
        table = Table(title="System Configuration")
        table.add_column("Setting", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Batch Size", str(system_config.batch_size))
        table.add_row("Max Workers", str(system_config.max_workers))
        table.add_row("Face Detection Confidence", str(system_config.face_detection_confidence))
        table.add_row("Face Similarity Threshold", str(system_config.face_similarity_threshold))
        table.add_row("Thumbnail Size", str(system_config.thumbnail_size))
        table.add_row("Context Thumbnail Size", str(system_config.context_thumbnail_size))
        table.add_row("Use GPU", str(system_config.use_gpu))
        table.add_row("Memory Limit (GB)", str(system_config.memory_limit_gb))
        table.add_row("Checkpoint Interval", str(system_config.checkpoint_interval))
        
        console.print(table)
        
        # Show catalog paths
        console.print(f"\n[bold]Base Path:[/bold] {config_manager.base_path}")
        console.print(f"[bold]Catalogs Path:[/bold] {config_manager.catalogs_path}")
        console.print(f"[bold]Master DB Path:[/bold] {config_manager.master_db_path}")
        
    except Exception as e:
        console.print(f"[bold red]Error showing configuration: {e}[/bold red]")
        sys.exit(1)

@cli.command()
@click.option('--catalog1', required=True, help='First catalog name')
@click.option('--catalog2', required=True, help='Second catalog name')
@click.option('--threshold', type=float, default=0.85, help='Similarity threshold')
def compare(catalog1: str, catalog2: str, threshold: float):
    """Compare faces between two catalogs"""
    
    try:
        console.print(f"[bold blue]Comparing catalogs: {catalog1} vs {catalog2}[/bold blue]")
        console.print(f"Similarity threshold: {threshold}")
        
        # Load first catalog
        catalog_manager1 = CatalogManager(catalog1)
        if not catalog_manager1._load_catalog():
            console.print(f"[bold red]Could not load catalog: {catalog1}[/bold red]")
            sys.exit(1)
        
        # This would implement cross-catalog comparison
        # For now, show that it's not implemented
        console.print("[yellow]Cross-catalog comparison feature coming soon![/yellow]")
        console.print("This feature will find matching faces between different catalogs.")
        
    except Exception as e:
        console.print(f"[bold red]Error comparing catalogs: {e}[/bold red]")
        sys.exit(1)

@cli.command()
@click.option('--catalog-name', required=True, help='Name of the catalog to test')
@click.option('--sample-size', type=int, default=10, help='Number of faces to test')
def benchmark(catalog_name: str, sample_size: int):
    """Benchmark search performance on a catalog"""
    
    try:
        console.print(f"[bold blue]Benchmarking catalog: {catalog_name}[/bold blue]")
        
        catalog_manager = CatalogManager(catalog_name)
        if not catalog_manager._load_catalog():
            console.print(f"[bold red]Could not load catalog: {catalog_name}[/bold red]")
            sys.exit(1)
        
        # Get catalog stats first
        stats = catalog_manager.get_catalog_statistics()
        total_faces = stats.get('total_faces', 0)
        
        if total_faces == 0:
            console.print("[yellow]No faces in catalog to benchmark[/yellow]")
            return
        
        console.print(f"Catalog has {total_faces} faces")
        console.print(f"Running benchmark with {sample_size} random searches...")
        
        # This would implement a proper benchmark
        # For now, show placeholder results
        console.print("[yellow]Benchmark feature coming soon![/yellow]")
        console.print("This will test:")
        console.print("  • Search latency")
        console.print("  • Memory usage")
        console.print("  • Accuracy metrics")
        console.print("  • Throughput statistics")
        
    except Exception as e:
        console.print(f"[bold red]Error during benchmark: {e}[/bold red]")
        sys.exit(1)

@cli.command()
def version():
    """Show version information"""
    
    console.print("[bold blue]Facial Recognition System[/bold blue]")
    console.print("Version: 1.0.0")
    console.print("Platform: macOS M1 Optimized")
    console.print("Author: Face Recognition Team")
    console.print("\n[bold]Features:[/bold]")
    console.print("  • Multi-catalog face detection and recognition")
    console.print("  • M1 GPU acceleration with Metal Performance Shaders")
    console.print("  • Crash-safe processing with resume capability")
    console.print("  • Real-time progress tracking with ETA")
    console.print("  • Thumbnail generation and visual comparison")
    console.print("  • Vector database for fast similarity search")
    console.print("  • Cross-catalog face matching")

if __name__ == '__main__':
    try:
        cli()
    except KeyboardInterrupt:
        console.print("\n[yellow]Operation cancelled by user[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[bold red]Unexpected error: {e}[/bold red]")
        sys.exit(1)
