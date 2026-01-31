import json
import os
from finance_compliance.models.data_models import ComplianceReport

class ReportGenerator:
    @staticmethod
    def export_json(report: ComplianceReport, output_path: str):
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report.model_dump_json(indent=2))
        print(f"[ReportGenerator] JSON report saved to {output_path}")

    @staticmethod
    def print_summary(report: ComplianceReport):
        print("\n" + "="*60)
        print(f"COMPLIANCE REPORT: {report.product_type.upper()}")
        print("="*60)
        
        print(f"Summary: {report.dialogue_summary}\n")
        
        print(f"Final Order Confirmed: {'[YES]' if report.final_order_confirmed else '[NO]'}")
        if report.final_order_evidence:
            print(f"Evidence: \"{report.final_order_evidence}\"")
        
        print("-" * 60)
        print(f"{'CATEGORY':<25} | {'STATUS':<12} | {'REQUIREMENT'}")
        print("-" * 60)
        
        for item in report.checklist:
            status_symbol = "✅" if item.status == "Confirmed" else ("⚠️" if item.status == "Incomplete" else "❌")
            print(f"{item.category[:23]:<25} | {status_symbol} {item.status[:9]:<9} | {item.requirement}")
            
            # Print details for non-confirmed items or critical ones
            if item.status != "Confirmed":
                 print(f"   > Analysis: {item.analysis}")
                 print(f"   > Quote:    \"{item.evidence}\"")
        
        print("="*60 + "\n")
