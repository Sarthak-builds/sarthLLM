import { PageHeader } from '@/components/layout/PageHeader'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { PretrainingTab } from './PretrainingTab'
import { SftTab } from './SftTab'

export default function DataPage() {
  return (
    <div>
      <PageHeader
        title="Data"
        description="What SarthLLM learned from: web text for pretraining, then small synthetic repair tasks for fine-tuning."
      />
      <Tabs defaultValue="pretraining">
        <TabsList>
          <TabsTrigger value="pretraining">Pretraining data</TabsTrigger>
          <TabsTrigger value="sft">SFT data</TabsTrigger>
        </TabsList>
        <TabsContent value="pretraining" className="pt-4">
          <PretrainingTab />
        </TabsContent>
        <TabsContent value="sft" className="pt-4">
          <SftTab />
        </TabsContent>
      </Tabs>
    </div>
  )
}
